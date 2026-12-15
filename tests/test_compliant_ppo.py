"""Offline contracts for the NERO force-pulse experiment. No checkpoints required."""
from types import SimpleNamespace

import numpy as np
import pytest

for dependency in ('torch', 'gymnasium', 'mujoco', 'scipy'):
    pytest.importorskip(dependency)

import torch
from sim.piper_fast_grasp import compliant_eval as audit
from sim.piper_fast_grasp import compliant_policy as policy


def test_balanced_push_and_prior_schedule():
    forces = [audit.command('low10', s)[0] for s in range(316000, 316048)]
    np.testing.assert_allclose(np.linalg.norm(forces, axis=1), 10.)
    np.testing.assert_allclose(np.mean(forces, axis=0), np.zeros(2), atol=1.e-12)
    assert audit.command('long', 0)[1] == 25
    assert audit.command('clean', 0)[1] == 0
    assert audit.command('prior', 313000)[0][1] == audit.command('prior', 315001)[0][1] == 10


def test_pulse_is_external_only_and_cleared_at_release_or_error():
    env = SimpleNamespace(model=SimpleNamespace(body=lambda name: SimpleNamespace(id=2)),
                          data=SimpleNamespace(site_xpos=np.array([[0., 0., .080]]),
                                               xfrc_applied=np.zeros((3, 6)), qvel=np.zeros(1)),
                          surface=.002, tip=0, dofs=[0], steps=0)
    tape = []

    def advance(action):
        tape.append(env.data.xfrc_applied.copy())
        if action is None:
            raise ValueError('cancel')
        env.steps += 1
    env.step = advance
    pulse = audit.Pulse(env, 'low10', 2)
    pulse.step(0)
    env.data.site_xpos[0, 2] = .056
    for _ in range(17):
        pulse.step(0)
    assert pulse.start == 1 and pulse.applied == 15
    expected = np.zeros_like(tape)
    expected[1:16, 2, 1] = 10
    np.testing.assert_allclose(tape, expected, atol=1e-12)
    info = pulse.report([np.zeros(2)]*18)
    assert info['yield_mm'] == 0 and info['spring_rmse_mm'] > 0
    assert 'yield_mm' not in pulse.report([])
    with pytest.raises(ValueError, match='cancel'):
        audit.Pulse(env, 'low6', 2).step(None)
    assert not env.data.xfrc_applied.any()


def test_extended_option_limits_and_recovery():
    sample = torch.ones(4, dtype=torch.long)
    window = policy.Window(sample, True)
    z = torch.tensor([.035, .035, .055, .035])
    width = torch.tensor([.06, .049, .060, .060])
    valid = torch.tensor([True, True, True, False])
    motions = []
    for t in range(21):
        active, mode = window.decide(sample, z, width, valid)
        assert active.tolist() == [t in (0, 10), False, False, False]
        assert not mode[1:].any()
        motions.append(int(mode[0]))
    assert motions == ([1]*4+[2]*6)*2+[0]


def test_observation_and_actor_output():
    obs = torch.zeros(3, 12)
    obs[:, 0] = 1./3
    obs[:, 2] = .25
    idx = torch.arange(1, 4)
    features = policy.features(obs, obs, idx)
    assert features.shape == (3, 24)
    torch.testing.assert_close(features[:, 12], torch.ones(3))
    torch.testing.assert_close(features[:, -3:], torch.eye(3))
    action = policy.alternative(obs, idx)
    torch.testing.assert_close(action[:, 0], torch.tensor([0., .0065, .009]))
    assert torch.all(action[:, 4] > 0)
    for extended in (False, True):
        actor = policy.OptionActor(extended)
        logits = actor(features)
        assert logits.shape == (3, 4)
        logits.sum().backward()
        assert torch.isfinite(actor[0].weight.grad).all()


def test_cpu_selection_and_actual_exposure(tmp_path, monkeypatch):
    from sim.piper_fast_grasp import compliant_sweep as sweep

    base = tmp_path/'base'
    base.write_bytes(b'student')
    monkeypatch.setattr(audit, 'BASE', base)
    common = dict(table=False, top=False, seed=318000, options=[0], measured_s=2.2, success=True)
    rows = [dict(common, case='clean', requested_ticks=0, applied_ticks=0),
            dict(common, case='low10', requested_ticks=15, applied_ticks=15, yield_mm=12., spring_rmse_mm=6.),
            dict(common, case='long', requested_ticks=25, applied_ticks=9)]
    rows[-1].update(options=[0, 1], success=False, measured_s=None)
    summary = audit.summary(rows)
    assert summary['low10']['paired'] == summary['low10']['pushed_success'] == 1
    assert summary['long']['pushed'] == 1 and summary['long']['full_push'] == summary['long']['paired'] == 0
    score = sweep.rank(rows)
    assert score['triggers'] == 1 and score['score'] == pytest.approx(2-.3*(6+20)/2)
    cached = dict(rows=rows, policy=audit.RULE, base=audit.digest(base))
    assert sweep.checked_rows(cached, audit.RULE, 318000, 1, sweep.SELECTION) == rows
    with pytest.raises(ValueError, match='Incompatible'):
        sweep.checked_rows(cached, audit.RULE, 316000, 1, sweep.SELECTION)
    with pytest.raises(ValueError, match='Incompatible'):
        sweep.checked_rows(cached, None, 318000, 1, sweep.SELECTION)
    del cached['base']
    with pytest.raises(ValueError, match='Incompatible'):
        sweep.checked_rows(cached, audit.RULE, 318000, 1, sweep.SELECTION)


def test_release_position_and_response_target():
    pulse = object.__new__(audit.Pulse)
    pulse.force, pulse.duration = audit.command('low10', 2)
    pulse.case, pulse.start, pulse.applied, pulse.peak_speed = 'low10', 1, 15, 1.
    clean = np.zeros((16, 2))
    pulse.tips = clean+(1.-np.exp(-np.arange(16)/7.))[:, None]*pulse.force/500.
    result = pulse.report(clean)
    assert result['yield_mm'] == pytest.approx(20.*(1.-np.exp(-15/7.)))
    assert result['spring_rmse_mm'] == pytest.approx(0.)


def test_same_physical_target_without_intervention(tmp_path, monkeypatch):
    from sim.piper_fast_grasp import mit_ppo as prior
    gripper = tmp_path/'gripper.json'
    gripper.write_text('{"simulated_amplitude": 10}')
    monkeypatch.setattr(prior.Plant, 'gripper_config', gripper)
    plant = prior.Plant(100, prior.TOPCAM_SCENE)
    base, path = tmp_path/'base.pt', tmp_path/'head.pt'
    saved = prior.export(prior.network(), 0, 100, prior.TOPCAM_SCENE, centered=True)
    prior.save(base, saved)
    model = policy.OptionActor(False)
    with torch.no_grad():
        model[-1].weight.zero_()
        model[-1].bias.fill_(0.)
        model[-1].bias[0] = 1.
    payload = dict(version=policy.VERSION, base=policy.digest(base), actor=model.state_dict())
    prior.save(path, payload)
    one = audit.controller(base, None, plant)
    two = audit.controller(base, path, plant)
    plant.reset(seed=133)
    state = SimpleNamespace(q=plant.q, width=plant.width)
    pose = plant.seen
    for i in range(3):
        if i == 1:
            two.clock = 0
        a, b = one.predict(state, pose), two.predict(state, pose)
        for aa, bb in zip(a, b):
            np.testing.assert_array_equal(aa, bb)
        one.accept()
        two.accept()
    assert two.options == [0]
    two.progress = None
    two.predict(state, pose)
    assert not two.options
    prior.save(path, dict(payload, base='wrong'))
    with pytest.raises(ValueError, match='Incompatible'):
        audit.controller(base, path, plant)
    payload['actor']['0.weight'][0, 0] = float('nan')
    prior.save(path, payload)
    with pytest.raises(ValueError, match='Nonfinite'):
        audit.controller(base, path, plant)


def test_batched_dls_and_spring():
    pytest.importorskip('mujoco_warp')
    from sim.piper_fast_grasp.compliant_gpu import solve
    from sim.piper_fast_grasp.compliant_ppo import spring_loss

    torch.manual_seed(331)
    jac = torch.randn(3, 6, 7, dtype=torch.float64)
    delta = torch.tensor([[.015, .01, -.005, .10]]*3, dtype=torch.float64)
    q = torch.zeros(3, 7, dtype=torch.float64)
    eye = torch.eye(6, dtype=torch.float64)
    rot = torch.eye(3, dtype=torch.float64).expand(3, 3, 3)
    bounds = torch.stack([-torch.ones(7), torch.ones(7)])
    out, _, _ = solve(q, jac, rot, delta, torch.full((3,), .1), torch.ones(3), bounds, eye)
    for j, row in zip(jac, out):
        rhs = torch.tensor([.015, .01, -.005, 0., 0., .10], dtype=torch.float64)
        expected = j.T @ torch.linalg.solve(j @ j.T + .00035*eye, rhs)
        torch.testing.assert_close(row, expected)
    nominal = torch.tensor([[.03, .01]])
    offset = torch.tensor([[0., .01]])
    assert spring_loss(nominal+offset, nominal, offset).item() == pytest.approx(0.)
    assert spring_loss(nominal-offset, nominal, offset).item() > .9
