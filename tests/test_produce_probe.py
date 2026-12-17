"""r10 controller and vision regression tests. No cameras, ROS or robot."""

from threading import Event
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")
pytest.importorskip("scipy")

from sim.piper_fast_grasp import produce_probe as u
from sim.piper_fast_grasp import produce_recovery as p
from sim.piper_fast_grasp import produce_recovery_check as check
from sim.piper_fast_grasp import produce_speed_real as speed
from sim.piper_fast_grasp.produce_probe_session import ProbeSession
from sim.piper_fast_grasp.produce_probe_window import Controls
from sim.piper_fast_grasp.produce_refeed_check import RefeedBench, Table

pytestmark = pytest.mark.skipif(
    not (u.OUT / "policy.npz").is_file(), reason="local r10 candidate"
)


def frame(angle=0):
    pose = np.eye(4)
    pose[:3, 3] = [-0.39, -0.02, 0.024]
    pose[:2, 0] = np.cos(angle), np.sin(angle)
    return SimpleNamespace(
        poses={"banana": pose},
        count={"banana": 1},
        labels={"banana": "banana-1 FP 3D"},
        models=SimpleNamespace(support={"banana": 0.0}),
    )


def observe(loop, v, t):
    return loop.observe(v, t, t, SimpleNamespace(qd=[0.0] * 7, joint_stamp=t))


def test_G_diagnostic_and_no_queued_start():
    loop, keys = ProbeSession(), Controls()
    loop.pause("USER")
    for t in range(4):
        assert observe(loop, frame(1.2), t) is None
    assert "偏航" in loop.blocker
    assert not keys.handle(loop, None, 3.0, ord("g"))
    title, detail = keys.lines(loop, None, 3.1)
    assert "手动暂停" in title and "G 未启动" in detail and "偏航" in detail
    for t in range(4, 7):
        lock = observe(loop, frame(np.pi), t)
    assert lock and "READY" in keys.lines(loop, lock, 6.0)[1]
    assert not keys.handle(loop, lock, 6.0, 255)
    assert keys.handle(loop, lock, 6.0, ord("G"))
    assert not keys.handle(loop, None, 6.1, ord("p"))
    assert not loop.auto


def test_reobserve_after_empty_and_stale():
    loop = ProbeSession()
    loop.auto = True
    loop.after = 1.0
    assert observe(loop, frame(), 1.0) is None and not loop.auto
    loop.auto = True
    empty = frame()
    empty.labels.clear()
    assert observe(loop, empty, 1.1) is None and loop.reason == "EMPTY"
    for i in range(4):
        t = 1.2 + i * 0.03
        lock = observe(loop, frame(), t)
    assert lock and not loop.start(lock, t)
    assert loop.start(lock, t, go=True)


def test_shadow_195804():
    if not (u.OUT / "r9.mcap").exists():
        pytest.skip("local log")
    from scripts.produce_probe.replay import inspect

    report = inspect(dict(np.load(u.OUT / "policy.npz")))
    assert [row["replay"] for row in report["r9"]] == ["open", "press", "press"]
    assert [row["log"] for row in report["r9"]] == ["open", "press", "press"]
    assert all(row["preflight"] and row["choice"] == "lift" for row in report["shadow"])
    assert report["shadow"][0]["tick"] == 136


@pytest.fixture
def calibrated(monkeypatch):
    # The Legion runtime already has the r9 range patch. Local r7 does not.
    monkeypatch.setattr(speed, "CENTER", p.CENTER)
    monkeypatch.setattr(speed, "HALF", p.HALF)
    monkeypatch.setattr(check, "LiveSession", ProbeSession)


def test_picks_only_after_probe_and_new_lock(calibrated):
    traces = check.check()
    for rows in traces:
        first = next(i for i, r in enumerate(rows) if r["phase"] == "probe")
        carry = next(i for i, r in enumerate(rows) if r["decision_stage"] == u.CARRY)
        assert rows[carry]["tip_z"] > rows[first]["tip_z"] + 0.01
        assert all(r["jaw_request"] == 0.018 for r in rows[first:carry])
        assert all(
            r["decision_stage"] == u.CARRY for r in rows if r["phase"] == "reopen"
        )
        assert all(
            r["decision_stage"] == u.VIEW for r in rows if r["decision"] == "pick"
        )
    assert traces[3][-1]["reacquisitions"] == 2
    assert traces[4][-1]["phase"] == "observe"


def test_three_same_uid_continuous(calibrated):
    loop = ProbeSession()
    keys = Controls()
    a = loop.actor
    sim = RefeedBench(a.limits)
    sim.setup({})
    t = sim.table
    hold = t.home, 0.076
    for i in range(3):
        t.placements["banana"] = np.array([-0.39, -0.02, 0.0])
        Table.place(t, "banana")
        for _ in range(40):
            t.tick(*hold)
        for j in range(4):
            v = check.frame(t, ["banana"])
            lock = loop.observe(v, monotonic(), monotonic(), a.read_checked(sim.read))
            if j < 3:
                assert lock is None
        assert lock and lock.track.uid == "banana-1"
        assert lock.track.stamp > loop.after
        assert keys.handle(loop, lock, monotonic(), ord("G") if not i else 255)
        sim.name = "banana"
        sim.z = t.d.body("banana").xipos[2]
        sim.held_lift = sim.ratio = 0.0
        sim.origin = sim.impact = None
        sim.monitor = True
        a.execute(lock, sim.read, sim, monotonic, Event(), pace=False)
        hold = sim.hold
        for _ in range(45):
            t.tick(*hold)
        sim.monitor = False
        assert a.status == "swing" and sim.impact is not None and sim.held_lift > 0.07
        loop.completed(a.held_at)
        assert loop.auto and loop.cycles == i + 1 and loop.frames.latest is None
