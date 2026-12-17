"""Recorded banana miss, closure ablation and interface regression."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("scipy")
pytest.importorskip("cv2")
from scripts.banana_retry.recording import OUT, model, record, replay
from scripts.banana_retry.rollout import Experiment
from sim.piper_fast_grasp import produce_speed_check
from sim.piper_fast_grasp.produce_banana import Banana
from sim.piper_fast_grasp.produce_speed_real import Measured

pytestmark = pytest.mark.skipif(
    not all(
        p.exists()
        for p in (
            OUT / "163635.jsonl",
            OUT / "selected.npz",
            Path("outputs/produce_speed/edges/selected.npz"),
        )
    ),
    reason="Local banana trial and policy files required",
)


@pytest.mark.parametrize("clock", ["joint", "command"])
def test_reconstruction_has_no_bilateral_hold(clock):
    rows = record()
    assert len(rows) == 178 and rows[0]["uid"] == "banana-2"
    result = replay(model(), rows, timebase=clock)
    assert result["lift_mm"] < 5 and result["both_ms"] == 0
    assert 39 < result["at_lift_mm"] < 41


def test_same_pose_grasp_and_release():
    e = Experiment()
    x = Banana().residual
    for old in (x * 0, np.r_[x[:3], np.zeros(5)]):
        assert e.trial(old)["lift"] < 0.01
    for candidate in (np.r_[np.zeros(3), x[3:]], x):
        r = e.trial(candidate)
        assert r["lift"] > 0.10 and r["both"] >= 25
        assert not r["hit"] and r["peak"] < 5 and r["tray"] and r["rise"] > 0.10


def test_jitter_contact_regression():
    r = Experiment().trial(Banana().residual, 64052, 0, jitter=True)
    assert not r["hit"] and r["tray"] and r["peak"] < 5


def test_other_fruits_and_bridge_steps(monkeypatch):
    a = Banana()
    for name in ["carrot", "lemon"]:
        assert a.pick_params(name) == Measured.pick_params(name)
    monkeypatch.setattr(produce_speed_check, "Measured", Banana)
    traces = produce_speed_check.check()
    for cycle in traces:
        gaps = [r["target"][-1] for r in cycle]
        assert max(abs(np.diff(gaps))) <= 0.00160001
        assert all(0.018 <= g <= 0.084 for g in gaps)
