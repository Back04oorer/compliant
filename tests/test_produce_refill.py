"""Device-free checks for the random replenishment benchmark."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")
pytest.importorskip("scipy")

from scripts.produce_probe import refill as r
from scripts.produce_probe.refill_report import summary
from sim.piper_fast_grasp.produce_probe import OUT as POLICY


def test_paired_drops():
    for seed in range(25):
        free, loose, aligned, center, soft = [
            r.sample(seed, m, "carrot")
            for m in ("free", "loose", "aligned", "center", "soft")
        ]
        np.testing.assert_equal(free.aim, aligned.aim)
        np.testing.assert_equal(loose.aim, center.aim)
        np.testing.assert_equal(center.aim, soft.aim)
        assert np.all(abs(free.aim - r.CENTER) <= r.HALF)
        assert np.all(abs(center.aim - r.CENTER) <= [0.056, 0.095])
        np.testing.assert_equal(center.qpos[3:], aligned.qpos[3:])
        np.testing.assert_equal(free.qpos[3:], loose.qpos[3:])
        for d in [loose, aligned, center]:
            np.testing.assert_equal(free.qvel, d.qvel)
            assert d.wait == free.wait
        assert 42 <= soft.wait <= 93
        assert soft.qpos[2] < center.qpos[2]
        assert np.linalg.norm(soft.qvel) < np.linalg.norm(center.qvel)


@pytest.mark.skipif(not (POLICY / "policy.npz").exists(), reason="local r10 weights")
def test_refill_moves_prop_without_resetting_arm():
    b = r.RefeedBench(r.ProbeSession().actor.limits)
    b.setup({})
    t = b.table
    before = t.d.qpos[t.pos].copy()
    drop = r.sample(217830, "free", "lemon")
    r.put(t, drop)
    np.testing.assert_equal(before, t.d.qpos[t.pos])
    for _ in range(4):
        t.tick(t.home, 0.076)
    assert t.d.joint("lemon_free").qpos[2] < drop.qpos[2]
    before = t.d.qpos[t.pos].copy()
    r.remove(t, "lemon")
    np.testing.assert_equal(before, t.d.qpos[t.pos])


def camera(profile):
    # A deterministic mock of the RGB-D boundary, independent of CUDA.
    cam = r.RGBD.__new__(r.RGBD)
    cam.profile = profile
    cam.t = SimpleNamespace(d=SimpleNamespace(time=0.0))
    cam.clear()
    cam.reset_noise(41)
    cam.cost = []
    cam.capture = lambda: (None, None)
    cam.view = SimpleNamespace(models=None, labels={}, poses={}, count={})

    def track(rgb, depth, stamp):
        cam.view.labels["fruit"] = str(stamp)
        cam.view.poses["fruit"] = np.full((4, 4), stamp)

    cam.view.track = track
    return cam


@pytest.mark.parametrize(
    "profile,lo,hi", [("clean", 5, 5), ("noisy", 8, 13), ("stress", 12, 22)]
)
def test_fps_delay_and_snapshot(profile, lo, hi):
    cam = camera(profile)
    delivered = []
    for tick in range(300):
        cam.t.d.time = tick * r.DT
        result = cam.poll()
        if result is None:
            continue
        stamp, snap = result
        assert lo <= tick - round(stamp / r.DT) <= hi
        assert float(snap.labels["fruit"]) == stamp
        assert snap.poses["fruit"][0, 0] == stamp
        delivered.append(stamp)
    assert delivered == sorted(set(delivered))
    assert len(delivered) + cam.skipped + len(cam.pending) == 45
    assert (cam.skipped == 0) == (profile == "clean")
    cam.clear()
    assert not cam.pending


def test_streak_does_not_join_scenes_or_skip_timeouts():
    ok = {
        "uid": "banana-1",
        "fruit": "banana",
        "seen": True,
        "status": "swing",
        "success": True,
        "held_lift": 0.12,
        "distance": 0.61,
        "hold_after_throw": True,
        "first_phase": "transfer",
    }
    missed = {
        "fruit": "banana",
        "seen": True,
        "status": "timeout",
        "reason": "banana-2 轮廓贴边",
    }
    rows = [
        dict(ok, n=1, scene=1),
        dict(ok, n=2, scene=2),
        dict(ok, n=3, scene=2),
        dict(missed, n=4, scene=2),
        dict(ok, n=5, scene=2),
        dict(ok, n=1, scene=1),
    ]
    metrics = summary(rows)
    assert metrics["longest_success_run"] == 2
    assert metrics["direct_transfer"] == 5
    assert metrics["outcomes"] == {"success": 5, "edge": 1}
    assert metrics["trials_with_correct_class_fp3d"] == 6
    assert summary([missed | {"n": 1, "scene": 1}])["start"] == 0
