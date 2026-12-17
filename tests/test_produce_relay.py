"""The next pickup must follow fresh measurements and preserve the simulated arm."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")
pytest.importorskip("scipy")
import itertools

from sim.piper_fast_grasp import produce_relay as r
from sim.piper_fast_grasp.produce_vision import Track

WEIGHTS = Path("outputs/produce_wrist/relay5/selected.npz")


def test_target_must_be_live_unambiguous_and_in_the_rectangle():
    vision = r.Tracker(None)
    pose = np.eye(4)
    pose[:2, 3] = r.CENTER + r.HALF
    track = Track("carrot-1", pose, 0.04)
    vision.tracks["carrot"] = track
    assert not r.acquire(vision, 0.05)
    track.hits += 1
    assert r.acquire(vision, 0.05)[1] == "carrot-1"
    assert not r.acquire(vision, 0.26)
    pose[1, 3] += 0.001
    assert not r.acquire(vision, 0.05)
    pose[:2, 3] = r.CENTER - r.HALF
    vision.tracks["banana"] = Track("banana-1", pose, 0.04, hits=2)
    assert not r.acquire(vision, 0.05)
    vision.grasp("banana")
    assert r.acquire(vision, 0.05)[1] == "carrot-1"


@pytest.fixture
def relay():
    if not WEIGHTS.exists() or not r.arc.BASE.exists():
        pytest.skip("Requires local simulation checkpoints")
    return r.Relay(850010, WEIGHTS)


def test_no_waypoint_or_reset_between_six_throws(monkeypatch, relay):
    t = relay
    start = t.d.time

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected reset or trajectory generator")

    for name in ("reset", "solve", "plan", "handoff", "move", "transit", "throw_start"):
        monkeypatch.setattr(t, name, forbidden)
    rows = list(r.run(t, r.Feeder(r.ppo.NAMES, 6)))
    assert len({x.uid for x in rows}) == 6
    assert t.d.time - start == pytest.approx(t.clock * 0.01)
    assert all(x.status == "ok" for x in rows)
    for a, b in itertools.pairwise(rows):
        assert a.released < a.transition < a.finish == b.approach < a.impact
        assert b.direct_transfer and a.following == b.uid
    assert t.vision.held is None


def test_delayed_same_class_refill_holds_then_reregisters(relay):
    t = relay
    assert t.offer("banana")
    while t.completed == 0:
        t.step()
    first = t.results.popleft()
    hold = t.hold.copy()
    assert np.linalg.norm(hold - t.home) > 0.1
    for _ in range(250):
        t.step()
        assert t.phase == "wait"
        np.testing.assert_allclose(t.d.ctrl[:7], hold)
    assert t.offer("banana")
    for _ in range(40):
        t.step()
        if t.active:
            break
    assert t.active.direct_transfer
    assert first.uid == "banana-1" and t.active.uid == "banana-2"
    assert t.phase == "transfer"
    for _ in range(400):
        t.step()
        if t.results:
            break
    second = t.results.popleft()
    assert second.uid == "banana-2" and second.status == "ok"


def test_no_pose_fallback_if_camera_is_blind(relay):
    t = relay
    t.observe = lambda: None
    assert t.offer("lemon")
    for _ in range(40):
        t.step()
    assert t.active is None and t.phase == "wait"
