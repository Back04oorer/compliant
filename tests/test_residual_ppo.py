"""Simulation-only contracts for the continuous force response and audit."""
from types import SimpleNamespace

import numpy as np
import pytest

for dependency in ('torch', 'gymnasium', 'mujoco', 'scipy'):
    pytest.importorskip(dependency)

import torch
from sim.piper_fast_grasp import mit_ppo, mit_student
from sim.piper_fast_grasp import residual_policy as policy
from sim.piper_fast_grasp.residual_eval import AuditPulse, probe_load, report, return_time
from sim.piper_fast_grasp.residual_observer import measurements, observer
from sim.piper_fast_grasp.residual_student import ResidualStudent


def test_damped_displacement_then_release():
    k = torch.tensor([300., 400., 650.])
    d = torch.zeros(3, 2)
    v = torch.zeros_like(d)
    force = torch.tensor([[10., -5.]]).expand_as(d)
    for _ in range(100):
        d, v = policy.integrate(d, v, force, k)
    torch.testing.assert_close(d, force/k[:, None], atol=1e-6, rtol=1e-5)
    for _ in range(100):
        d, v = policy.integrate(d, v, torch.zeros_like(d), k)
    assert d.abs().max() < 1e-6


def test_causal_gate_and_identical_inactive_targets():
    response = policy.Response(torch.full((4,), 400.))
    x = torch.zeros(4, 12)
    x[:, 7] = 1.8
    x[2, 7] = 0.  # already closed
    x[3, 2] = 1.2  # above approach
    force = torch.tensor([[0., 10.], [0., 1.], [0., 10.], [0., 10.]])
    action = torch.randn(4, 5)
    tilt = torch.rand(4)
    sample = torch.ones(4, 5)
    for i in range(25):
        features = response.observe(x, force)
        assert features.shape == (4, policy.INPUTS)
        assert policy.network()(features).shape == (4, policy.OUTPUTS)
        result, w = response.correct(x, action, tilt, sample)
        assert torch.equal(result[1:], action[1:]) and torch.equal(w[1:], tilt[1:])
        assert (response.mix[0] > 0).item() == (i > 0)
    assert result[0, 1] > 0
    for _ in range(40):
        response.observe(x, torch.zeros_like(force))
        result, w = response.correct(x, action, tilt, sample)
    assert torch.equal(result, action) and torch.equal(w, tilt)
    assert not response.action.any()


def test_estimator_observes_previous_command_and_velocity_change():
    q, v, target, new_v = torch.randn(4, 2, 7)
    x = measurements(q, v, target, new_v)
    assert x.shape == (2, 28)
    torch.testing.assert_close(x[:, 14:21]/20., target-q)
    torch.testing.assert_close(x[:, 21:]/15., new_v-v)
    assert observer()(x).shape == (2, 2)


def test_release_requires_five_consecutive_samples():
    near, far = np.array([.004, .006]), np.array([.008, .008])
    target = np.zeros(2)
    assert return_time([near]*12+[far]+[near]*5, target, 8) == .1
    assert return_time([far]*46+[near]*5, target, 0) is None
    assert return_time([near]*4, target, 0) is None


def test_audit_distinguishes_return_completion_and_truncated_push():
    row = dict(case='long', requested_ticks=25, applied_ticks=25, table=False, top=False,
               measured_s=3., success=True, options=[0, 1], return_s=.25)
    result = report([row, dict(row, success=False, return_s=.15),
                     dict(row, return_s=None), dict(row, applied_ticks=12, return_s=None,
                                                  options=[0], success=False)])['long']
    assert result['n'] == 4 and result['full_push'] == 3
    assert result['success'] == result['returns'] == 2
    assert result['returned_success'] == 1 and result['median_return_s'] == .20
    assert result['interventions'] == 3


def test_same_probe_motion_less_force_when_yielding():
    assert probe_load(14, 0.) == pytest.approx(16.)
    assert probe_load(14, .010) == pytest.approx(8.)
    assert probe_load(14, .030) == 0.
    assert probe_load(20, -.1) == 25.
    assert probe_load(39, 0.) < probe_load(29, 0.)
    env = SimpleNamespace(model=SimpleNamespace(body=lambda name: SimpleNamespace(id=0)),
                          data=SimpleNamespace(site_xpos=np.array([[0., 0., .053]]),
                                               xipos=np.array([[.01, 0., .08]]),
                                               xfrc_applied=np.zeros((1, 6)), qvel=np.zeros(1)),
                          surface=0., tip=0, dofs=[0], steps=0)
    tape = []

    def step(action):
        tape.append(env.data.xfrc_applied[0].copy())
        env.steps += 1

    env.step = step
    pulse = AuditPulse(env, 'probe', 0, [np.zeros(2)]*45)
    for _ in range(43):
        pulse.step(None)
    info = pulse.metrics([], np.zeros(2))
    assert info['peak_n'] == pytest.approx(8.) and info['applied_ticks'] == 40
    assert not env.data.xfrc_applied.any() and not np.array(tape)[40:].any()
    assert info['return_s'] is None


def test_inactive_residual_replays_the_frozen_student(tmp_path, monkeypatch):
    jaw = tmp_path/'gripper.json'
    jaw.write_text('{"simulated_amplitude": 10}')
    monkeypatch.setattr(mit_ppo.Plant, 'gripper_config', jaw)
    plant = mit_ppo.Plant(100, mit_ppo.TOPCAM_SCENE)
    base, path = tmp_path/'base.pt', tmp_path/'correction.pt'
    saved = mit_ppo.export(mit_ppo.network(), 0, 100, mit_ppo.TOPCAM_SCENE, centered=True)
    saved['lift_feedback'] = mit_student.TOPCAM_LIFT
    mit_ppo.save(base, saved)
    estimator = observer()
    for layer in estimator.parameters():
        layer.data.zero_()
    payload = dict(version=policy.VERSION, actor=policy.network().state_dict(), observer=estimator.state_dict(),
                   base=mit_student.digest(base))
    mit_ppo.save(path, payload)
    baseline = mit_student.MitStudent(mit_student.load(base), plant)
    residual = ResidualStudent(base, path, plant)
    plant.reset(seed=133)
    state = SimpleNamespace(q=plant.q, qd=np.zeros(7), width=plant.width, stamp=1.)
    for i in range(5):
        state.stamp += .01
        if i == 1:
            residual.clock = 0
        for a, b in zip(baseline.predict(state, plant.seen), residual.predict(state, plant.seen)):
            np.testing.assert_array_equal(a, b)
        baseline.accept()
        residual.accept()
    assert residual.options == [0]*4
    residual.progress = None
    residual.predict(state, plant.seen)
    assert not residual.options
    residual.accept()
    residual.clock = 0
    state.qd[0] = np.nan
    with pytest.raises(ValueError, match='速度'):
        residual.predict(state, plant.seen)
    mit_ppo.save(path, dict(payload, base='mismatch'))
    with pytest.raises(ValueError, match='Incompatible'):
        ResidualStudent(base, path, plant)
