"""Exercise the Legion r9 adapter without ROS or a physical camera."""

from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")
pytest.importorskip("scipy")
from sim.piper_fast_grasp import produce_recovery as p
from sim.piper_fast_grasp import produce_speed_real as base
from sim.piper_fast_grasp.produce_recovery_check import check
from sim.piper_fast_grasp.produce_recovery_live import zone
from sim.piper_fast_grasp.produce_recovery_real import LiveSession, Reacquire

local = pytest.mark.skipif(not (p.OUT / "policy.npz").is_file(), reason="local weights")


def view(active=True):
    pose = np.eye(4)
    pose[:3, 3] = [-0.505, 0, 0.022]
    return SimpleNamespace(
        labels={"banana": "FP 3D"} if active else {},
        count={"banana": 1},
        poses={"banana": pose},
        models=SimpleNamespace(support={"banana": 0.0}),
    )


def test_new_pose_generation():
    q = Reacquire()
    q.reset()
    old = q.request
    q.reset()
    for _ in range(3):
        old.update(view(), monotonic(), monotonic())
    assert q.lock("banana") is None
    q.reset()
    r = q.request
    for _ in range(3):
        r.update(view(), monotonic(), monotonic())
    assert r.get("banana") and not r.get("carrot")
    r.update(view(False), monotonic(), monotonic())
    for _ in range(4):
        r.update(view(), monotonic(), monotonic())
    assert not q.lock("banana")


def test_zone():
    base_pose = np.eye(4)
    base_pose[2, 3] = -0.998
    np.testing.assert_equal(
        zone(np.diag([1000, 1000, 1]), base_pose),
        [[-560, -165], [-260, -165], [-260, 135], [-560, 135]],
    )


@local
def test_measured_adapter(monkeypatch):
    monkeypatch.setattr(base, "CENTER", p.CENTER)
    monkeypatch.setattr(base, "HALF", p.HALF)
    groups = check()
    assert len(groups) == 6
    assert groups[3][-1]["reacquisitions"] == 2 and groups[3][-1]["decision"] == "swing"
    assert groups[4][-1]["phase"] == "observe"
    assert all(len(r["target"]) == 8 for group in groups for r in group)


@local
def test_no_automatic_restart_after_empty_or_same_id():
    loop = LiveSession()

    def see(v):
        t = monotonic()
        return loop.observe(
            v, t, monotonic(), SimpleNamespace(qd=[0.0] * 7, joint_stamp=t)
        )

    loop.auto = True
    loop.after = monotonic()
    see(view(False))
    for _ in range(4):
        lock = see(view())
    assert lock and not loop.start(lock, monotonic())
    loop.auto = True
    loop.last_uid = lock.track.uid
    lock = see(view())
    assert not loop.start(lock, monotonic())
    assert loop.start(lock, monotonic(), True)
