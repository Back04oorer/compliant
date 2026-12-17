"""Offline checks for the low arc, with no hardware imports or transports."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("scipy")
pytest.importorskip("cv2")

from scripts.produce_arc65.evaluate import arc, flight, stats
from scripts.produce_arc65.logs import LOG, attempts, summarize
from scripts.produce_arc65.train import timings
from scripts.produce_side.bench import Bench
from sim.piper_fast_grasp.produce_arc65 import NAMES, OUT, R6, LowArc
from sim.piper_fast_grasp.produce_side import BUDGET, Side
from sim.piper_fast_grasp.produce_side_check import POSES

local = pytest.mark.skipif(
    not all(
        f.exists()
        for f in (
            OUT / "selected.npz",
            R6 / "selected.npz",
            Path("outputs/toss_audit/selected.npz"),
        )
    ),
    reason="requires local PPO checkpoints",
)


def test_signed_distance_and_rise_do_not_count_a_rebound_or_contact():
    row = {
        "hit": "",
        "release": 41,
        "ratio": 0.72,
        "estimated_peak": 0.75,
        "landed": True,
        "distance": 0.65,
        "lift": 0.15,
        "rise": 0.058,
        "cross": 0.05,
        "vx": 0.1,
        "vy": -1.86,
        "vz": 1.08,
        "recontact": False,
        "torque": [0.0] * 7,
        "clearance": [0.1] * 7,
    }
    assert flight(row) and arc(row)
    for change in (
        {"hit": "speed"},
        {"ratio": 1},
        {"estimated_peak": 1},
        {"release": 0},
        {"lift": 0.05},
        {"landed": False},
        {"distance": -0.65},
        {"vy": 1.8},
        {"cross": 0.35},
        {"recontact": True},
    ):
        assert not flight({**row, **change})
    for change in ({"rise": 0.005}, {"rise": 0.13}, {"vz": -1.1}):
        assert not arc({**row, **change})
    summary = stats(
        [
            row,
            {**row, "distance": 0.71},
            {**row, "recontact": True},
            {**row, "rise": 0.006},
        ]
    )
    assert [summary[k] for k in ("n", "clean", "arc", "on_target")] == [4, 3, 2, 1]


@local
def test_three_from_hold_are_smooth_and_form_an_arc():
    b = Bench()

    def roll(actor):
        b.a = actor
        start = None
        rows = []
        for i, (name, pose) in enumerate(zip(NAMES, POSES)):
            row = b.run(name, 0, pose=pose, initial=start, measure=True)
            assert not row["hit"]
            assert row["transfer"] == (i > 0)
            assert flight(row)
            assert max(row["torque"] / BUDGET) < 1
            assert min(row["clearance"]) > 0
            start = b.end
            rows.append(row)
        return rows

    before = roll(Side.trained())
    actor = LowArc.trained()
    original = actor.params.copy()
    after = roll(actor)
    np.testing.assert_array_equal(original, actor.params)
    assert all(arc(r) and 0.55 < r["distance"] < 0.75 for r in after)
    for key in ["motion_s", "pick_s", "work", "path", "jerk_rms", "backswing"]:
        assert sum(r[key] for r in after) < sum(r[key] for r in before)
    with pytest.raises(RuntimeError, match="simulation only"):
        actor.execute()


@local
@pytest.mark.parametrize(
    "fruit,seed,strength",
    [("banana", 71197, 1.0), ("carrot", 325010, 0.0), ("carrot", 521172, 1.0)],
)
def test_swing_clears_the_table(fruit, seed, strength):
    b = Bench()
    b.a = LowArc.trained()
    r = b.run(fruit, seed, strength, measure=True)
    assert not r["hit"]
    assert r["ratio"] < 1 and r["estimated_peak"] < 1


@local
@pytest.mark.skipif(not LOG.exists(), reason="requires local r6 trace")
def test_r6_capture_can_be_replayed_without_moving_hardware():
    records = list(attempts(LOG))
    assert len(records) == 5
    assert sum(len(rows) for rows, _ in records) == 892
    result = summarize(*records[-1])
    assert result["uid"] == "carrot-15"
    assert result["target_error"] < 2e-7
    assert result["estimate_replay_error"] < 1e-7
    assert result["inferred_rejected_qd_not_measured"] == {
        "axis": 1,
        "possible_rad_s": [2.73, -2.73],
    }
    times = timings()
    assert all(
        t.min() >= 1 and len(t) == len(rows) - 1 for t, (rows, _) in zip(times, records)
    )
    b = Bench()
    b.a = LowArc.trained()
    r = b.run(
        "carrot",
        4,
        pose=result["pose"],
        intervals=times[-1],
        measure=True,
        lock_z=result["z"],
    )
    assert not r["hit"]
    assert np.isclose(np.resize(times[-1], 300).cumsum(), r["pick_s"] * 1000).any()
