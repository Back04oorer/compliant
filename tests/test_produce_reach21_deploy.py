"""r21 offline-to-measured parity tests. No camera, ROS or CAN."""

from pathlib import Path

import numpy as np
import pytest

from scripts.produce_reach21 import middle, runtime, variant
from scripts.produce_reach21.envelope import extension
from scripts.produce_wrist.bounds import inside
from scripts.produce_wrist.policy import NAMES, features
from scripts.produce_wrist.runtime import load_network
from sim.piper_fast_grasp.produce_recovery import CENTER, HALF


def test_union_matches_simulated_locks():
    for x in [-0.56, -0.51, -0.4801, -0.48, -0.41, -0.36, -0.3599, -0.3345, -0.26]:
        for y in [-0.215, -0.165, 0, 0.135, 0.1351, 0.16, 0.185, 0.1851]:
            xy = np.array([x, y])
            assert (inside(xy, 0, CENTER, HALF) or extension(xy)) == middle.middle(
                xy, 0
            )


@pytest.mark.skipif(
    not Path("outputs/produce_reach21/selected.npz").exists(),
    reason="requires local weights",
)
def test_deployed_selection_matches_frozen_ppo():
    base = load_network()
    deployed = runtime.Wrist21(base)
    with np.load(runtime.OUT / "selected.npz") as model:
        expected = variant.Adapt(base, model["w"], None)
    for idx, p, *_ in middle.sample() + middle.perimeter():
        obs = features(p[:2], p[2], NAMES[idx % 3])
        np.testing.assert_array_equal(deployed(obs), expected(obs))


def test_wrong_model_fails_before_use(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "OUT", tmp_path)
    (tmp_path / "candidate.json").write_text("{}")
    (tmp_path / "selected.npz").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="r21"):
        runtime.Wrist21(None)
