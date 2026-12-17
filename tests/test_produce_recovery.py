"""Offline r9 regression, including causal checks of the learned recovery actions."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("scipy")
pytest.importorskip("cv2")

from scripts.produce_recovery import episodes
from scripts.produce_recovery.continuous import check
from scripts.produce_recovery.evaluate import stats
from scripts.produce_recovery.final import final_init
from sim.piper_fast_grasp import produce_recovery as p
from sim.piper_fast_grasp.produce_recovery_loop import FreshView, Session

local = pytest.mark.skipif(
    not all(
        path.exists()
        for path in [
            p.OUT / "policy.npz",
            p.OUT / "range.npz",
            p.OUT / "trim.npz",
            Path("outputs/produce_refeed/r7.jsonl"),
            Path("outputs/produce_arc65/selected.npz"),
        ]
    ),
    reason="local r9 training artifacts",
)


def test_area_and_yaw():
    for x in [-0.56, -0.26, -0.47, -0.27]:
        for y in [-0.165, 0.135]:
            assert p.supported(np.array([x, y]), 0.4 + np.pi)
    for x, y in [(-0.5601, 0.0), (-0.2599, 0.0), (-0.37, 0.136), (-0.4, -0.166)]:
        assert not p.supported(np.array([x, y]), 0.0)
    assert not p.supported(np.array([-0.4, 0.0]), 0.401)


def fake_view(x=-0.37, label="FP 3D"):
    pose = np.eye(4)
    pose[:3, 3] = [x, 0.0, 0.026]
    return SimpleNamespace(
        poses={"carrot": pose},
        labels={"carrot": label},
        count={"carrot": 1},
        models=SimpleNamespace(support={"carrot": 0.0}),
    )


def see(vision, view):
    for i in range(3):
        vision.update(view, 1 + i * 0.042, 1.01 + i * 0.042)


def test_vision_requires_fresh_stable_pose():
    vision = FreshView()
    see(vision, fake_view(-0.504))
    assert vision.lock("carrot") is not None and vision.lock("lemon") is None
    vision.reset()
    assert vision.lock("carrot") is None
    for view in [
        fake_view(-0.59),
        fake_view(label="FP 2D"),
        fake_view(label="FP 3D EDGE"),
    ]:
        vision.reset()
        see(vision, view)
        assert vision.lock("carrot") is None
    vision.reset()
    see(vision, fake_view())
    vision.update(fake_view(), 1.14, 1.5)
    assert vision.lock("carrot") is None


@local
def test_double_retry_comes_from_ppo():
    final_init()
    weights = p.load()

    def play(w, mode="double"):
        return episodes.run(8063404, mode, p.Policy(w))[0]

    r = play(weights)
    assert r["good"] and len(r["fresh"]) == 2
    for a in ["open", "lift", "pick"]:
        assert r["commands"].count(a) == 2
    assert np.linalg.norm(np.diff(r["fresh"], axis=0)) > 0.06
    # Suppress only the learned PICK logit. All sensors and physics are unchanged.
    altered = {k: v.copy() for k, v in weights.items()}
    altered["b2"][p.PICK] -= 1000.0
    control = play(altered)
    assert not control["fresh"] and "lift" in control["commands"]
    assert (
        control["status"] == "pause" and not control["release"] and not control["hit"]
    )
    assert control["commands"][:-1] == r["commands"][: len(control["commands"]) - 1]
    good = play(weights, "normal")
    assert good["good"] and not good["fresh"]
    absent = play(weights, "absent")
    assert (
        absent["status"] == "no_target"
        and not absent["fresh"]
        and not absent["release"]
    )


@local
def test_veto_cannot_initiate_retry():
    final_init()
    weights = p.load()
    weights["b2"][p.SWING] += 1000.0
    r, _ = episodes.run(8063404, "moved", p.Policy(weights))
    assert r["status"] == "veto" and r["commands"] == ["swing"] and not r["fresh"]
    assert r["release"] == 0 and r["lift"] == 0.0


@local
def test_paused_session_does_not_rearm():
    v = FreshView()
    s = Session(v)
    see(v, fake_view())
    lock = v.lock("carrot")
    assert not s.start(lock, 1.1)
    assert s.start(lock, 1.1, go=True)
    s.actor.stop("pause")
    s.completed(2.0)
    assert not s.start(lock, 2.05, go=True)
    for j in range(3):
        v.update(fake_view(), 2.1 + 0.04 * j, 2.1 + 0.04 * j)
    assert not s.start(v.lock("carrot"), 2.2)


@local
def test_original_table_contact():
    final_init()
    r, _ = episodes.run(
        5910036, "normal", p.Policy(p.load()), pose=[-0.56, -0.165, np.pi + 0.40]
    )
    assert not r["hit"] and r["arc"]
    assert r["ratio"] < 1 and r["estimated_peak"] < 1
    assert stats([]) == {"n": 0}


@local
def test_continuous_transfer_with_misaligned_second_pick():
    rows = check(3)
    assert [r["fruit"] for r in rows] == list(p.NAMES)
    assert [len(r["fresh"]) for r in rows] == [0, 1, 0]
    assert max(r["peak"] for r in rows) < 1.0
