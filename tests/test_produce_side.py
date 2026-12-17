"""MuJoCo-only regression checks for the negative-Y throwing policy."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("scipy")
pytest.importorskip("cv2")

from scripts.produce_side.bench import FIELDS, SHAPE, Bench, domain, scene
from scripts.produce_side.evaluate import clean
from scripts.produce_side.train import reward
from sim.piper_fast_grasp.produce_side import BUDGET, MANUAL, NAMES, OUT, SPEED, Side

local = pytest.mark.skipif(
    not (OUT / "selected.npz").exists()
    or not Path("outputs/toss_audit/selected.npz").exists(),
    reason="requires local PPO checkpoints",
)


def test_score_uses_signed_range_and_rejects_high_or_failed_throws():
    row = {
        "distance": 0.54,
        "vy": -2.0,
        "vx": 0.0,
        "vz": 0.14,
        "rise": 0.001,
        "lift": 0.15,
        "cross": 0.01,
        "recontact": False,
        "landed": True,
        "release": 42,
        "hit": "",
        "ratio": 0.7,
        "height": 0.2,
        "accel": [15.0] * 7,
    }
    assert clean(row)
    assert reward(row) > reward({**row, "distance": 0.31})
    for change in (
        {"vy": 2.0, "distance": -0.54},
        {"cross": 0.4},
        {"rise": 0.07, "vz": 1.3},
        {"recontact": True},
        {"hit": "speed"},
        {"hit": "torque"},
        {"landed": False},
    ):
        assert not clean({**row, **change})
        assert reward(row) > reward({**row, **change})


def test_randomization_is_seeded_and_does_not_accumulate():
    t = scene("carrot", SHAPE["carrot"][1])
    first = domain(t, "carrot", np.random.default_rng(811), 1.0)
    before = {k: getattr(t.m, k).copy() for k in FIELDS}
    assert not np.array_equal(before["body_mass"], t.original["body_mass"])
    assert not np.array_equal(
        before["actuator_gainprm"], t.original["actuator_gainprm"]
    )
    domain(t, "carrot", np.random.default_rng(99), 1.0)
    assert domain(t, "carrot", np.random.default_rng(811), 1.0) == first
    for k in FIELDS:
        np.testing.assert_array_equal(getattr(t.m, k), before[k])
    assert domain(t, "carrot", np.random.default_rng(1), 0.0) == (0, 25)
    for k in FIELDS:
        np.testing.assert_array_equal(getattr(t.m, k), t.original[k])


@local
def test_joint_envelope_never_clips_measured_state():
    a = Side.trained()
    np.testing.assert_allclose(np.rad2deg(SPEED), [180] * 3 + [225] * 4)
    assert (a.limits[0] >= MANUAL[0]).all() and (a.limits[1] <= MANUAL[1]).all()
    for direction in [-1, 1]:
        pos = a.limits[int(direction > 0)] - 0.012 * direction
        a.d.qpos[a.pos] = pos
        a.d.qvel[a.vel] = direction * SPEED * 0.8
        out = a.pd_target("swing", pos + direction, 0.04)
        assert ((out - pos) * direction <= 0.0).all()
        np.testing.assert_array_equal(pos, a.d.qpos[a.pos])
        np.testing.assert_allclose(direction * SPEED * 0.8, a.d.qvel[a.vel])
    with pytest.raises(RuntimeError, match="simulation only"):
        a.execute()


@local
def test_one_by_one_from_hold_without_ik(monkeypatch):
    b = Bench()
    b.a = Side.trained()

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected motion planning")

    monkeypatch.setattr(b.a, "solve", forbidden)
    monkeypatch.setattr(b.a, "plan", forbidden)
    start = None
    for name, pose in zip(
        NAMES, [[-0.39, -0.035, 0.21], [-0.355, 0.055, 2.95], [-0.37, -0.038, -0.19]]
    ):
        phases = []

        def capture(t, phase, row, phases=phases):
            phases.append(phase)

        r = b.run(name, 0, initial=start, pose=pose, capture=capture)
        assert phases[0] == ("approach" if start is None else "transfer")
        assert clean(r) and r["distance"] > 0.35 and r["landing"] == ["grasp_table"]
        assert r["distance"] == pytest.approx(r["origin"][1] - r["impact"][1])
        assert max(r["peak"] / SPEED) < 1 and max(r["torque"] / BUDGET) < 1
        assert min(r["clearance"]) > 0
        assert b.a.timing["flow_ticks"] - b.a.timing["open_tick"] == 34
        start = b.end


@local
@pytest.mark.parametrize(
    "name,seed,shape,pose",
    [
        ("banana", 834085, 1, [-0.27, 0.135, 0.4]),
        ("banana", 989041, 5, [-0.47, 0.135, 0.4]),
        ("carrot", 834188, 2, [-0.27, 0.135, np.pi + 0.4]),
    ],
)
def test_corner_does_not_touch_table_or_cross_j6(name, seed, shape, pose):
    b = Bench()
    b.a = Side.trained()
    r = b.run(name, seed, 1.0, shape=shape, pose=pose)
    assert not r["hit"]
    assert r["clearance"][5] > 0.01
    assert r["ratio"] < 1


@local
def test_delayed_wrist_reversal_keeps_effort_margin():
    b = Bench()
    b.a = Side.trained()
    r = b.run("banana", 972187, 1.0)
    assert not r["hit"] and r["torque"][6] < 0.9 * BUDGET[6]
