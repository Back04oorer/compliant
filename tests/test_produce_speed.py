"""Tests of the new feedback decoder and the two original speed failures."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("cv2")
pytest.importorskip("scipy")
from sim.piper_fast_grasp import produce_speed as speed
from sim.piper_fast_grasp.produce_relay import Feeder, ppo, run

WEIGHTS = speed.OUT / "edges" / "selected.npz"


def test_posture_is_continuous_and_offsets_do_not_accumulate():
    q = np.zeros(7)
    head = {
        "context": np.zeros((4, 100, 8)),
        "posture": np.ones((3, 4, 100, 8)),
        "0.bias": np.zeros(6),
        "modulation": np.ones((2, 4, 6)),
    }
    for q[3] in np.linspace(1, 2.1, 10):
        assert speed.posture(q).sum() == pytest.approx(1.0)
        assert (speed.posture(q) >= 0).all()
        assert np.allclose(speed.condition(head, q, 0)["context"], 1.0)
    assert not head["context"].any()
    assert not head["0.bias"].any()


def test_outward_target_only_does_not_clip_feedback():
    class Actor:
        def pd_target(self, phase, q, gap):
            return q

    class Example(speed.SpeedEnvelope, Actor):
        pos = vel = np.arange(7)
        attenuated = 0

    t = Example()
    t.d = type(
        "State",
        (),
        {"qpos": np.zeros(7), "qvel": np.array([3.5, -3.5, 4.0, -4.0, 4.6, -4.6, 5.1])},
    )()
    before = t.d.qvel.copy()
    action = np.array([1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0])
    out = t.pd_target("swing", action, 0.084)
    assert 0.0 < out[2] < 1.0 and out[3] == pytest.approx(-out[2])
    np.testing.assert_allclose(out[[0, 1, 4, 5, 6]], [1.0, -1.0, 0.0, 1.0, 0.0])
    np.testing.assert_array_equal(t.d.qvel, before)
    assert t.attenuated == 1


@pytest.mark.skipif(
    not WEIGHTS.exists() or not Path("outputs/produce_dr_01/long.npz").exists(),
    reason="Local simulation weights required",
)
@pytest.mark.parametrize(
    ("seed", "index", "name"), [(951042, 5, "carrot"), (951073, 4, "banana")]
)
def test_extreme_grasp_replay(seed, index, name):
    table = speed.SpeedRelay(seed, WEIGHTS)
    rows = list(run(table, Feeder(ppo.NAMES, 6)))
    assert len(rows) == 6
    assert table.peak == pytest.approx(table.peaks.max())
    assert table.peak < speed.fast.MAX_SPEED == 5.0
    row = rows[index - 1]
    assert row.name == name and row.status == "ok" and row.rise_m >= 0.10
    assert all(r.direct_transfer for r in rows[1:])
