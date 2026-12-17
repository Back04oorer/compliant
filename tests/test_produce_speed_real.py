"""Exercise the physical entry path with synthetic feedback and no device access."""

from pathlib import Path
from threading import Event
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")
from sim.piper_fast_grasp import produce_speed_live as live
from sim.piper_fast_grasp.produce_speed_check import Bench, check
from sim.piper_fast_grasp.produce_speed_real import WEIGHTS, Measured, Selector

pytestmark = pytest.mark.skipif(
    not WEIGHTS.exists() or not Path("outputs/produce_dr_01/long.npz").exists(),
    reason="Local checkpoints required",
)


def test_bench_keeps_arm_state_and_uses_transfer(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("controller must not integrate physics or plan")

    for method in ("reset", "tick", "move", "solve", "plan", "transit"):
        monkeypatch.setattr(Measured, method, forbidden)
    rows = check()
    assert [x[0]["phase"] for x in rows] == ["approach", "transfer", "transfer"]
    for cycle in rows:
        assert [r["action_id"] for r in cycle] == list(range(1, len(cycle) + 1))
        assert sum(r["phase"] == "close" for r in cycle) == 28
        assert len({r["pose_time"] for r in cycle}) == 1
        assert max(abs(np.diff([r["target"][7] for r in cycle]))) <= 0.00160001
        assert all(len(r["target"]) == 8 for r in cycle)


@pytest.mark.parametrize(
    "issue", ["speed", "stale", "camera", "ack", "mode", "stop", "start"]
)
def test_interruption_latches_hold(issue):
    sim = Bench("carrot")
    actor = Measured()
    stop = Event()
    lock = sim.supply("carrot", 0)

    def read():
        state = sim.read()
        if len(sim.targets) == 1:
            if issue == "speed":
                state.qd[6] = -5.0
            if issue == "stale":
                state.joint_stamp -= 0.1
            if issue == "mode":
                state.ready = False
        return state

    def rpc(op, **request):
        reply = sim(op, **request)
        if op == "start" and issue == "start":
            raise RuntimeError("start ack")
        if op == "target":
            if issue == "ack":
                reply["action_id"] = 99
            if issue == "stop":
                stop.set()
        return reply

    def frame():
        return monotonic() - (1.0 if issue == "camera" and sim.targets else 0.0)

    if issue == "stop":
        assert actor.execute(lock, read, rpc, frame, stop, pace=False) is None
    else:
        with pytest.raises(RuntimeError):
            actor.execute(lock, read, rpc, frame, stop, pace=False)
    assert sim.events == ["start"] + ([] if issue == "start" else ["target"]) + ["hold"]
    assert actor.fault and actor.resume is None


def view_data():
    pose = np.eye(4)
    pose[:3, 3] = [-0.39, -0.032, 0.018]
    return SimpleNamespace(
        poses={"carrot": pose},
        labels={"carrot": "carrot-1 FP 3D"},
        models=SimpleNamespace(support={"carrot": 0.014}),
        count={"carrot": 1},
    )


def test_requires_one_fresh_stable_id_in_region():
    s = Selector()
    v = view_data()
    assert s.update(v, 1.0, 1.01)[0] is None
    lock = s.update(v, 1.1, 1.12)[0]
    assert lock.track.uid == "carrot-1"
    v.count["carrot"] = 2
    assert s.update(v, 1.2, 1.21)[0] is None
    assert s.update(v, 1.3, 1.31)[0].track.uid == "carrot-2"
    assert s.update(v, 1.4, 1.61)[0] is None
    v.labels["lemon"] = "2D"
    assert s.update(v, 1.5, 1.51)[0] is None
    del v.labels["lemon"]
    v.poses["carrot"][0, 3] = -0.48
    s.update(v, 1.6, 1.61)
    assert s.update(v, 1.7, 1.71)[0] is None
    assert lock.track.pose[0, 3] == -0.39


def test_stale_lock_and_displaced_hold_are_rejected():
    sim = Bench("carrot")
    actor = Measured()
    lock = sim.supply("carrot", 0)
    actor.execute(lock, sim.read, sim, monotonic, Event(), pace=False)
    sim.result()
    with pytest.raises(ValueError, match="保持前"):
        actor.execute(lock, sim.read, sim, monotonic, Event(), pace=False)
    lock = sim.supply("banana", 1)
    actor.resume[1] += 0.1
    with pytest.raises(ValueError, match="保持姿态"):
        actor.execute(lock, sim.read, sim, monotonic, Event(), pace=False)
    assert sim.events.count("start") == 1


@pytest.mark.parametrize("trigger", [False, True])
def test_window_never_starts_from_camera_alone_or_repeats_g(monkeypatch, trigger):
    v = view_data()
    v.track = lambda *args: ((), 0)
    v.draw = lambda *args: None
    calls = []

    def execute(lock, *args):
        calls.append(lock.track.uid)
        return "done"

    actor = SimpleNamespace(last_uid=None, held_at=-np.inf, execute=execute)
    keys = iter([0] + [ord("g") if trigger else 0] * 10 + [ord("q")])
    monkeypatch.setattr(live.cv2, "waitKey", lambda _: next(keys))
    monkeypatch.setattr(live.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(live.cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(live.cv2, "destroyAllWindows", lambda: None)
    live.window(((None, None, monotonic()) for _ in range(12)), v, actor, None, None)
    assert calls == (["carrot-1"] if trigger else [])


def test_velocity_lead_keeps_high_speed_and_raw_feedback():
    feedback = np.array([3.9, -4.1, 0.0, 0.1, -1.0, 3.0, -3.5])
    original = feedback.copy()
    previous = np.array([4.1, -4.3, 0.0, 0.0, 0.0, 2.9, -3.4])
    predicted = Measured.velocity_input(feedback, previous)
    np.testing.assert_allclose(predicted, [3.9, -4.1, 0.0, 0.18, -1.6, 3.08, -3.58])
    np.testing.assert_array_equal(feedback, original)


def test_25ms_feedback_window():
    from scripts.produce_speed_real.lag_check import replay

    reports = list(replay(25))
    assert len(reports) == 3
    assert all(r["tray"] and r["peak_rad_s"] < 5.0 for r in reports)


def test_fresh_same_id_from_hold_uses_new_pose():
    sim = Bench("banana")
    actor = Measured()
    first = sim.supply("banana", 0, [-0.38926, -0.04158, 3.072])
    # Leave the measured target empty so the first motion cannot pick it.
    sim.table.d.joint("banana_free").qpos[:3] = [3.0, 2.0, -2.0]
    actor.execute(first, sim.read, sim, monotonic, Event(), pace=False)
    assert not sim.result()["tray"]
    offset = len(sim.targets)
    retry = sim.supply("banana", 1, [-0.385, -0.045, 3.072])
    retry.track.uid = first.track.uid
    result = actor.execute(retry, sim.read, sim, monotonic, Event(), pace=False)
    assert result["attempt"] == 2 and result["uid"] == first.track.uid
    start = sim.targets[offset]
    assert start["phase"] == "transfer"
    assert start["pose_time"] > first.track.stamp
    assert start["pose"] == retry.track.pose.tolist()
    assert start["pose"] != sim.targets[0]["pose"]
    assert sim.events.count("hold") == 2


@pytest.mark.parametrize("repeat", ["new_press", "held", "none"])
def test_window_same_uid_needs_another_g(monkeypatch, repeat):
    clock = [100.0]
    v = view_data()
    status = []
    v.track = lambda *args: ((), 0)

    def draw(rgb, marks, msg):
        status.append(msg)

    v.draw = draw
    calls = []
    actor = SimpleNamespace(last_uid=None, held_at=-np.inf)

    def execute(lock, *args):
        calls.append(lock.track)
        actor.last_uid = lock.track.uid
        actor.held_at = clock[0]
        return {"uid": lock.track.uid}

    actor.execute = execute

    class Immediate:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, fn, *args):
            result = fn(*args)
            return SimpleNamespace(done=lambda: True, result=lambda: result)

    def key(_):
        if not calls and "READY" in status[-1]:
            return ord("g")
        if calls and repeat == "held":
            return ord("g")
        if repeat == "new_press" and len(calls) == 1 and "RETRY" in status[-1]:
            return ord("g")
        return -1

    def frames():
        for i in range(40):
            clock[0] += 0.05
            if i == 4:
                v.poses["carrot"][0, 3] += 0.003
            yield None, None, clock[0]

    monkeypatch.setattr(live, "monotonic", lambda: clock[0])
    monkeypatch.setattr(live, "ThreadPoolExecutor", Immediate)
    monkeypatch.setattr(live.cv2, "waitKey", key)
    monkeypatch.setattr(live.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(live.cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(live.cv2, "destroyAllWindows", lambda: None)
    live.window(frames(), v, actor, None, None)
    assert len(calls) == (2 if repeat == "new_press" else 1)
    if len(calls) == 2:
        assert calls[0].uid == calls[1].uid
        assert calls[1].stamp - calls[0].stamp >= 0.7
        assert calls[1].pose[0, 3] != calls[0].pose[0, 3]
