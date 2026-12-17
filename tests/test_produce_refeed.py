"""CPU-only continuous pickup and command regression tests."""

from pathlib import Path
from threading import Event
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("scipy")
pytest.importorskip("cv2")

from sim.piper_fast_grasp import produce_refeed_live as live
from sim.piper_fast_grasp.produce_pick_loop import PickLoop
from sim.piper_fast_grasp.produce_refeed import APPROACH, CLOSE_Z, LiveRefeed
from sim.piper_fast_grasp.produce_refeed_check import SCENE, RefeedBench, check
from sim.piper_fast_grasp.produce_speed_real import CENTER, HALF

local = pytest.mark.skipif(
    not Path("outputs/produce_arc65/selected.npz").exists(), reason="local weights"
)


def scene(name="banana", x=-0.37, y=-0.01, yaw=0.0, uid=1, mode="FP 3D"):
    pose = np.eye(4)
    pose[:3, 3] = [x, y, 0.024]
    pose[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    return SimpleNamespace(
        poses={name: pose},
        labels={name: mode} if name else {},
        count={name: uid},
        models=SimpleNamespace(support={name: 0.0}),
    )


def observe(loop, view, stamp, stationary=True):
    for i in range(3):
        loop.observe(view, stamp + i * 0.03, stamp + i * 0.03 + 0.01, stationary)


def start():
    loop = PickLoop()
    observe(loop, scene(), 1.0)
    assert loop.take(False, 1.1) is None
    assert loop.take(True, 1.1)[1] is False
    assert loop.take(True, 1.1) is None
    return loop


def test_unlimited_supply_of_new_objects_including_same_class():
    loop = start()
    for idx in range(1, 1001):
        loop.completed({"outcome": "swing"}, 2.0 * idx)
        v = scene(("lemon", "banana", "carrot", "carrot")[idx % 4], uid=idx + 1)
        observe(loop, v, idx * 2.0 + 0.1)
        choice = loop.take(False, idx * 2.0 + 0.2)
        assert choice and not choice[1]
    assert loop.cycles == 1000


def test_empty_latched_even_while_settling_and_no_queued_g():
    loop = start()
    loop.completed({"outcome": "swing"}, 2.0)
    loop.observe(scene(None), 2.01, 2.02, False)
    assert not loop.auto and not loop.take(True, 2.03)
    observe(loop, scene("lemon"), 2.1)
    assert not loop.take(False, 2.2)
    assert loop.take(True, 2.2)[0].name == "lemon"


def test_reacquires_shifted_target_and_one_retry_even_when_id_changes():
    loop = start()
    loop.completed({"outcome": "miss"}, 2.0)
    observe(loop, scene(y=0.06, uid=4), 2.1)
    lock, retry = loop.take(False, 2.2)
    assert retry and lock.track.stamp > 2 and lock.track.pose[1, 3] == 0.06
    loop.completed({"outcome": "miss"}, 3.0)
    observe(loop, scene(uid=6), 3.1)
    assert not loop.auto and not loop.take(False, 3.2)


def test_same_sighting_does_not_cause_an_infinite_series_of_throws():
    loop = start()
    loop.completed({"outcome": "swing"}, 2.0)
    observe(loop, scene(), 2.1)
    assert loop.take(False, 2.2)[1]
    loop.completed({"outcome": "swing"}, 3.0)
    observe(loop, scene(), 3.1)
    assert not loop.take(False, 3.2)


@pytest.mark.parametrize(
    "view",
    [
        scene(mode="FP 2D"),
        scene(mode="EDGE FP 3D"),
        scene(y=0.136),
        scene(x=-0.471),
        scene(yaw=0.401),
    ],
)
def test_invalid_scene_does_not_trigger(view):
    loop = start()
    loop.completed({"outcome": "swing"}, 2.0)
    observe(loop, view, 2.1)
    assert not loop.take(False, 2.2) and not loop.take(True, 2.2)
    np.testing.assert_allclose(CENTER, [-0.37, -0.015])
    np.testing.assert_allclose(HALF, [0.1, 0.15])


def test_pause_stop_stale_and_timeout_do_not_rearm():
    for case in ["pause", "stale", "timeout", "old"]:
        loop = start()
        if case == "pause":
            loop.pause("user")
        loop.completed({"outcome": "swing"}, 2.0)
        if case == "stale":
            loop.observe(scene(), 2.1, 2.4, True)
        if case == "old":
            loop.observe(scene(), 1.99, 2.01, True)
        t = 4.0 if case == "timeout" else 2.5
        observe(loop, scene("lemon"), t)
        assert not loop.auto and not loop.take(False, t + 0.1)


def test_requires_new_three_frame_lock_and_quiet_joints():
    loop = start()
    loop.completed({"outcome": "swing"}, 2.0)
    observe(loop, scene("lemon"), 2.1, False)
    assert not loop.take(False, 2.2)
    for i in range(2):
        loop.observe(scene("lemon"), 2.2 + i * 0.03, 2.22 + i * 0.03, True)
        assert not loop.take(False, 2.3)
    loop.observe(scene("lemon"), 2.27, 2.28, True)
    assert loop.take(False, 2.3)[0].name == "lemon"


def test_reverse_sweep_clearance_blocks_banana_in_front_of_carrot():
    v = scene(y=-0.145)
    c = scene("carrot", y=0.006, yaw=np.pi)
    for field in ["labels", "count", "poses"]:
        getattr(v, field).update(getattr(c, field))
    v.models.support.update(c.models.support)
    loop = PickLoop()
    observe(loop, v, 1.0)
    assert not loop.take(True, 1.1) and "SPACE" in loop.status


@local
def test_simultaneous_props_and_moved_carrot():
    groups = check()
    assert [g[0]["fruit"] for g in groups] == [*SCENE, "carrot", "carrot"]
    for group in groups:
        assert all(len(row["target"]) == 8 for row in group)
        name = group[0]["fruit"]
        assert all(
            row["jaw_request"] >= APPROACH[name]
            for row in group
            if row["phase"] == "descend"
        )
    assert any(r["phase"] == "reopen" for r in groups[-2])
    assert all(r["phase"] != "swing" for r in groups[-2])
    assert groups[-1][0]["retry"] is True


@local
def test_low_effort_inhibits_swing_and_retry_without_reusing_lock():
    actor = LiveRefeed.trained()
    sim = RefeedBench(actor.limits)
    lock = sim.supply("banana", 0, np.array([-0.39, -0.035, 0.21]))

    def read():
        state = sim.read()
        state.effort = 0.0
        return state

    report = actor.execute(lock, read, sim, monotonic, Event(), pace=False)
    assert report["outcome"] == "miss" and report["close_z"] <= CLOSE_Z["banana"]
    assert not any(row["phase"] == "swing" for row in sim.targets)
    assert sim.events[-1] == "hold"
    with pytest.raises(ValueError, match="不能重放"):
        actor.execute(lock, read, sim, monotonic, Event(), pace=False)


@local
def test_estimated_speed_fault_is_not_treated_as_retry():
    actor = LiveRefeed.trained()
    sim = RefeedBench(actor.limits)
    lock = sim.supply("carrot", 0, np.array([-0.37, -0.05, 0.0]))

    def read():
        state = sim.read()
        if sim.targets:
            state.qd[0] = 2.73
        return state

    with pytest.raises(ValueError, match="估计 J1"):
        actor.execute(lock, read, sim, monotonic, Event(), pace=False)
    assert actor.fault and sim.events == ["start", "target", "hold"]


def test_live_window_does_not_retrigger_on_manual_refill(monkeypatch):
    calls = []
    clock = [0.0]
    keys = {4: ord("g"), 21: ord("g"), 24: ord("s")}

    class SimWorker:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def submit(self, fn, *args):
            result = fn(*args)
            return SimpleNamespace(done=lambda: True, result=lambda: result)

    def execute(lock, *_):
        calls.append((lock.name, round(clock[0] * 10)))
        actor.held_at = clock[0]
        return {"outcome": "swing"}

    actor = SimpleNamespace(execute=execute, read_checked=lambda read: read())
    view = scene()
    view.track = lambda *_: ((), 0)
    view.draw = lambda *args: None

    def stream():
        for i in range(1, 25):
            clock[0] = i * 0.1
            name = (
                "banana"
                if i <= 5
                else "lemon"
                if i <= 10
                else None
                if i < 14
                else "carrot"
            )
            view.__dict__.update(scene(name).__dict__)
            yield None, None, clock[0]

    monkeypatch.setattr(live, "ThreadPoolExecutor", SimWorker)
    monkeypatch.setattr(live, "monotonic", lambda: clock[0])
    monkeypatch.setattr(live.cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(
        live.cv2, "waitKey", lambda _: keys.get(round(clock[0] * 10), -1)
    )
    monkeypatch.setattr(live.cv2, "getWindowProperty", lambda *_: 1.0)
    monkeypatch.setattr(live.cv2, "destroyAllWindows", lambda: None)
    live.window(
        stream(),
        view,
        actor,
        lambda: SimpleNamespace(qd=[0.0] * 7, joint_stamp=clock[0]),
        None,
    )
    assert calls == [("banana", 4), ("lemon", 9), ("carrot", 21)]
