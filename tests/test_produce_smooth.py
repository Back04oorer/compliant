"""Offline regression tests for r12. No ROS, devices or camera."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("scipy")
pytest.importorskip("cv2")
pytest.importorskip("torch")

from scripts.produce_smooth import policy as p
from scripts.produce_smooth.combine import combine
from scripts.produce_smooth.train import reward
from sim.piper_fast_grasp.produce_speed_real import Measured


class Parent:
    def begin(self, selection, seed):
        pass

    def pd_target(self, phase, q, gap):
        self.last_args = phase, gap
        return q

    velocity_input = staticmethod(Measured.velocity_input)


class Example(p.Smooth, Parent):
    def __init__(self):
        self.action = np.zeros(14)
        self.pos = self.vel = np.arange(7)
        self.kp = self.kd = np.ones(7)
        self.d = SimpleNamespace(qpos=np.zeros(7), qvel=np.zeros(7))
        self.begin(None, None)


def test_sustained_feedback_and_single_spike():
    a = Example()
    a.prev_phase = "approach"
    v = np.full(7, 0.35)
    first = a.velocity_input(v, 0 * v) - v
    second = a.velocity_input(2 * v, v) - 2 * v
    assert np.all((0 < first) & (first < second) & (second < 0.8 * v))
    np.testing.assert_allclose(a.velocity_input(v, v), v)


def test_high_speed_braking_does_not_hide_raw_reading():
    a = Example()
    a.prev_phase = "descend"
    v = np.zeros(7)
    v[-1] = 3.65
    prev = v.copy()
    prev[-1] += 0.12
    np.testing.assert_allclose(a.velocity_input(v, prev), v)


@pytest.mark.parametrize(
    "raw,prev,label", [(3.15, 3.1, "原始反馈"), (2.85, 2.25, "独立外推")]
)
def test_unfiltered_guard(raw, prev, label):
    a = Example()
    a.prev_phase = "transfer"
    with pytest.raises(ValueError, match=label):
        a.velocity_input(np.full(7, raw), np.full(7, prev))
    a.diagnostics = True
    a.velocity_input(np.full(7, raw), np.full(7, prev))
    assert max(a.raw_peak, a.guard_peak) >= 1


def test_transition_history_and_passthrough():
    a = Example()
    a.pd_target("approach", np.ones(7), 0.06)
    y = a.pd_target("descend", np.zeros(7), 0.05)
    np.testing.assert_allclose(y, 0.7 * 0.58)
    assert a.last_args == ("descend", 0.05)
    np.testing.assert_array_equal(a.pd_target("swing", np.ones(7), 0.04), 1.0)
    v = np.full(7, 0.45)
    np.testing.assert_array_equal(
        a.velocity_input(v, v * 0), Measured.velocity_input(v, v * 0)
    )
    a.begin(None, None)
    assert a.prev_phase is None and a.guard_peak == a.raw_peak == 0.0
    np.testing.assert_array_equal(a.prev_drive, 0.0)
    np.testing.assert_array_equal(a.prev_delta, 0.0)


def test_reserve_head_and_limits():
    rng = np.random.default_rng(31)
    x, z = rng.normal(size=(9, 12)), rng.normal(size=(9, 20))
    c = combine(x, z)
    np.testing.assert_array_equal(c[:, :12], x)
    np.testing.assert_array_equal(c[:, 12:], z[:, 12:14])
    a = Example()
    value = a.pd_target("transfer", np.full(7, 4.0), 0.06)
    np.testing.assert_allclose(value[:3], 0.617 * p.SPEED[:3])
    assert reward({"fault": "estimate"}) == reward({"fault": "torque"}) < 0


def test_reject_invalid_coefficients(tmp_path):
    f = tmp_path / "bad.npz"
    for invalid in [np.zeros((9, 13)), np.full((9, 14), np.nan)]:
        np.savez(f, coef=invalid)
        with pytest.raises(ValueError, match="coefficients"):
            p.Actor.load(f)


@pytest.mark.skipif(
    not (p.OUT / "r12.npz").is_file(), reason="requires local r12 weights"
)
def test_r12_model_and_wrist_are_compatible():
    from scripts.produce_wrist import policy as wrist
    from scripts.produce_wrist.runtime import load_network

    a = p.Actor.load(p.OUT / "r12.npz")
    old = load_network()
    for name in p.NAMES:
        obs = wrist.features(p.CENTER, 0.92, name)
        np.testing.assert_allclose(a.select(obs), old(obs))
        values = p.context(name, [*p.CENTER, 0.92], True) @ a.coef
        assert p.expand(values).shape[1] == 7


def test_additional_approach_gain_does_not_change_later_commands():
    a, b = Example(), Example()
    b.action = np.r_[np.zeros(14), 0.31, 0.27]
    b.begin(None, None)
    assert (
        a.pd_target("transfer", np.ones(7), 0.08)
        < b.pd_target("transfer", np.ones(7), 0.08)
    ).all()
    b.prev_drive = a.prev_drive.copy()
    for phase in ("descend", "close", "probe", "swing"):
        np.testing.assert_allclose(
            a.pd_target(phase, np.ones(7), 0.03), b.pd_target(phase, np.ones(7), 0.03)
        )


def test_recorded_transfer_uses_same_context_in_training_and_replay():
    xy, yaw = p.CENTER, 0.5
    sel = SimpleNamespace(
        name="carrot", track=SimpleNamespace(xyza=lambda: ([*xy, 0.02], yaw))
    )
    a = Example()
    a.resume = np.zeros(7)
    a.coef = np.random.default_rng(121).normal(size=(9, 16))
    a.begin(sel, None)
    x = p.context("carrot", [*xy, yaw], True)
    np.testing.assert_allclose(a.params12, p.expand(x @ a.coef))
    np.testing.assert_allclose(
        p.context("carrot", [*xy, yaw + np.pi], True), x, atol=1e-6
    )
