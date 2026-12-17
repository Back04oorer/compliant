"""Simulation-only contracts for the continuous force response and audit."""
import argparse
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

for dependency in ('torch', 'gymnasium', 'mujoco', 'scipy'):
    pytest.importorskip(dependency)

import torch
from sim.piper_fast_grasp import mit_ppo, mit_student
from sim.piper_fast_grasp import residual_policy as policy
from sim.piper_fast_grasp.compliant_eval import SINE_CASES, SWEEP, TRAVEL_CASES, XYZ_CASES, command
from sim.piper_fast_grasp.compliant_vision import SurfaceTracker, surface_pixels
from sim.piper_fast_grasp.residual_eval import (AuditPulse, local_recovery, paired_response, probe_load, report,
                                                return_time, seconds, timing_ticks, travel_time)
from sim.piper_fast_grasp.residual_observer import measurements, observer
from sim.piper_fast_grasp.residual_student import FreeMotion, QuietStart, ResidualStudent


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
    assert observer(3)(x).shape == (2, 3)


def test_spatial_force_preserves_norm_and_covers_both_vertical_signs():
    xy = torch.tensor([[3., -4.]]*6)
    xy[-1].zero_()
    mode = torch.tensor([.1, .25, .4, .5, .9, .37])
    elevation = torch.tensor([.4, .1, .9, .2, .8, .1])
    force = policy.spatial_force(xy, mode, elevation)
    torch.testing.assert_close(force.norm(dim=1), xy.norm(dim=1))
    torch.testing.assert_close(force, torch.tensor([[3., -4., 0.], [0., 0., -5.], [0., 0., 5.],
                                                    [2.4, -3.2, -3.], [2.4, -3.2, 3.], [0., 0., 0.]]))


def test_vertical_response_and_fade_without_rotation():
    response = policy.Response(torch.full((2,), 400.), axes=3)
    x = torch.zeros(2, 12)
    x[:, 7], x[:, 2] = 1.8, .6  # open at 56 mm
    force = torch.tensor([[0., 0., 10.], [0., 0., -10.]])
    raw, sample, tilt = torch.zeros(2, 5), torch.zeros(2, 5), torch.ones(2)
    for _ in range(25):
        obs = response.observe(x, force)
        action, _ = response.correct(x, raw, tilt, sample)
    assert obs.shape == (2, 28)
    assert policy.network(axes=3)(obs).shape == action.shape
    assert action[0, 2] > 0 > action[1, 2]
    assert not action[:, [0, 1, 3]].any()
    for _ in range(30):
        response.observe(x, torch.zeros_like(force))
        action, _ = response.correct(x, raw, tilt, sample)
    assert torch.equal(action, raw)


@pytest.mark.parametrize('case', (*XYZ_CASES, *SINE_CASES, 'feather'))
def test_three_axis_pulse_only_loads_wrist_and_measures_paired_motion(case):
    force, ticks = command(case, 322007)
    np.testing.assert_allclose(force, command(case, 322007)[0])
    if case in XYZ_CASES:
        assert 5 <= np.linalg.norm(force) <= 16 and 8 <= ticks <= 25
    else:
        peak = .5 if case == 'feather' else float(case.removeprefix('sine').removeprefix('_back'))
        assert np.linalg.norm(force) == pytest.approx(peak)
        assert ticks == 25
    if case in XYZ_CASES and case != 'random3d':
        assert np.linalg.norm(force) == pytest.approx(10.)
        assert ticks == 25
        assert (force[2] > 0) == case.endswith('up')
        assert np.linalg.norm(force[:2]) == pytest.approx(10/np.sqrt(2) if case.startswith('oblique') else 0.)
    env = SimpleNamespace(model=SimpleNamespace(body=lambda name: SimpleNamespace(id={'gripper_base': 1}[name])),
                          data=SimpleNamespace(site_xpos=np.array([[0., 0., .053]]),
                                               xipos=np.zeros((3, 3)), xfrc_applied=np.zeros((3, 6)),
                                               qvel=np.zeros(1)), surface=0., tip=0, dofs=[0], steps=0)
    tape = []
    start = env.data.site_xpos[0].copy()

    def step(action):
        tape.append(env.data.xfrc_applied.copy())
        env.data.site_xpos[0] += env.data.xfrc_applied[1, :3]*.0001
        env.steps += 1

    env.step = step
    pulse = AuditPulse(env, case, 322007, [])
    if case in TRAVEL_CASES:
        pulse.scheduled = 0
    for _ in range(ticks+1):
        pulse.step(None)
    expected = np.zeros_like(tape)
    factors = np.sin(np.pi*(np.arange(ticks)+.5)/ticks) if case in SINE_CASES else np.ones(ticks)
    expected[:ticks, 1, :3] = force*factors[:, None]
    np.testing.assert_allclose(tape, expected)
    assert not env.data.xfrc_applied.any()
    info = pulse.metrics([start]*(ticks+1), np.zeros(2))
    np.testing.assert_allclose(info['force_xyz'], force)
    assert info['yield_mm'] == pytest.approx(.1*factors.sum()*np.linalg.norm(force))
    assert info['yield_50ms_mm'] == pytest.approx(.1*factors[:5].sum()*np.linalg.norm(force))
    if case in SINE_CASES:
        np.testing.assert_allclose(info['along_force_mm'], .1*np.linalg.norm(force)*factors.cumsum())
        assert info['impulse_ns'] == pytest.approx(.01*np.linalg.norm(force)*factors.sum())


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


@pytest.mark.parametrize('axes,version', [(2, policy.VERSION), (3, policy.XYZ_VERSION),
                                         (3, policy.TRANSIT_VERSION), (3, policy.TOUCH_VERSION),
                                         (3, policy.WIDE_VERSION), (3, policy.SUSTAIN_VERSION)])
def test_inactive_residual_replays_the_frozen_student(tmp_path, monkeypatch, axes, version):
    jaw = tmp_path/'gripper.json'
    jaw.write_text('{"simulated_amplitude": 10}')
    monkeypatch.setattr(mit_ppo.Plant, 'gripper_config', jaw)
    plant = mit_ppo.Plant(100, mit_ppo.TOPCAM_SCENE)
    base, path = tmp_path/'base.pt', tmp_path/'correction.pt'
    saved = mit_ppo.export(mit_ppo.network(), 0, 100, mit_ppo.TOPCAM_SCENE, centered=True)
    saved['lift_feedback'] = mit_student.TOPCAM_LIFT
    mit_ppo.save(base, saved)
    wide = version in (policy.WIDE_VERSION, policy.SUSTAIN_VERSION)
    estimator = observer(axes, wide=wide)
    for layer in estimator.parameters():
        layer.data.zero_()
    transit = wide or version in (policy.TRANSIT_VERSION, policy.TOUCH_VERSION)
    payload = dict(version=version, actor=policy.network(axes=axes, transit=transit).state_dict(),
                   observer=estimator.state_dict(),
                   base=mit_student.digest(base))
    mit_ppo.save(path, payload)
    baseline = mit_student.MitStudent(mit_student.load(base), plant)
    residual = ResidualStudent(base, path, plant, wrist_reserve=version == policy.SUSTAIN_VERSION)
    if version == policy.WIDE_VERSION:
        with pytest.raises(ValueError, match='duration checkpoint'):
            ResidualStudent(base, path, plant, wrist_reserve=True)
    plant.reset(seed=133)
    if wide or version == policy.TOUCH_VERSION:
        assert policy.TOUCH_K[0] <= residual.stiffness <= policy.TOUCH_K[1]
        with pytest.raises(ValueError, match='N/m'):
            ResidualStudent(base, path, plant, 400.)
        # The predictor cannot see the real wrench or mutate the simulated plant.
        free = FreeMotion(plant)
        args = (plant.q, plant.data.qvel[plant.dofs], plant.q, plant.width)
        before = plant.data.qpos.copy()
        unloaded = free.velocity(*args)
        plant.data.xfrc_applied[plant.model.body('gripper_base').id, :3] = 2.
        np.testing.assert_array_equal(free.velocity(*args), unloaded)
        hypothetical = np.array([.25, 1., -10.])
        loaded = free.velocity(*args, wrist_force=hypothetical)
        assert free.consistent(args, hypothetical, loaded, unloaded)
        assert not free.consistent(args, -hypothetical, loaded, unloaded)
        np.testing.assert_array_equal(free.velocity(*args), unloaded)
        np.testing.assert_array_equal(plant.data.xfrc_applied[plant.model.body('gripper_base').id],
                                      [2., 2., 2., 0., 0., 0.])
        np.testing.assert_array_equal(plant.data.qpos, before)
        plant.data.xfrc_applied[:] = 0.
    state = SimpleNamespace(q=plant.q, qd=np.zeros(7), width=plant.width, stamp=1.)
    for i in range(5):
        state.stamp += .01
        if i == 1 and not transit:
            residual.clock = 0
        for a, b in zip(baseline.predict(state, plant.seen), residual.predict(state, plant.seen)):
            np.testing.assert_array_equal(a, b)
        baseline.accept()
        residual.accept()
    assert residual.options == [0]*(5 if transit else 4)
    residual.progress = None
    residual.predict(state, plant.seen)
    assert residual.options == ([0] if transit else [])
    residual.accept()
    if wide:
        # After an open-jaw rebound, ignore the forced low point for the lift blend.
        residual.progress = replace(residual.progress, min_height=.022)
        residual.response.mix.fill_(1.)
        residual.response.anchor[:, 2] = .110
        residual.observe(state, plant.seen)
        assert residual.pending.min_height == pytest.approx(.110)
        assert residual.features[8] == pytest.approx((.110-.020)/.025)
        assert residual.progress.min_height == .022
        residual.observe(SimpleNamespace(q=state.q, width=.04), plant.seen)
        assert residual.pending.min_height == .022
        residual.clock = policy.TRANSIT_WINDOW
        residual.response.tail.fill_(34.)
        state.stamp += .01
        residual.predict(state, plant.seen)
        assert residual.in_window == (version == policy.SUSTAIN_VERSION)
        residual.response.mix.zero_()
        residual.predict(state, plant.seen)
        assert not residual.in_window
    residual.clock = 0
    state.qd[0] = np.nan
    with pytest.raises(ValueError, match='速度'):
        residual.predict(state, plant.seen)
    mit_ppo.save(path, dict(payload, base='mismatch'))
    with pytest.raises(ValueError, match='Incompatible'):
        ResidualStudent(base, path, plant)


def test_full_range_observer_rejects_zero_innovation_and_preserves_large_vertical_force():
    model = observer(3, wide=True)
    x = torch.randn(12, 28)
    x[:, -7:] = 0.
    torch.testing.assert_close(model(x), torch.zeros(12, 3), rtol=0, atol=0)
    with pytest.raises(ValueError, match='XYZ'):
        observer(2, wide=True)
    response = policy.TransitResponse(torch.full((4,), 40.), touch=True, wide=True)
    x = torch.zeros(4, 12)
    x[:, 2], x[:, 7] = 2., 1.8
    f = torch.tensor([[0., 0., 0.], [.5, 0., 0.], [0., 0., -20.], [0., 0., 20.]])
    for tick in range(25):
        response.observe(x, f)
        if not tick:
            assert not response.mix.any()
    assert response.mix.tolist() == [0., 1., 1., 1.]
    torch.testing.assert_close(response.force, f)
    assert 0. < response.shift[1, 0] < response.shift[3, 2] <= .045
    assert response.shift[2, 2] < 0
    for _ in range(40):
        response.observe(x, torch.zeros_like(f))
    assert not response.mix.any()


def test_extra_sensitivity_requires_quiet_feedback_and_resets_on_timestamp_gap():
    detector = QuietStart()
    low = torch.tensor([[0., .2, 0.]])
    zero = torch.zeros_like(low)
    for _ in range(8):
        assert torch.equal(detector.apply(low, True, False), low)
    for _ in range(3):
        assert torch.equal(detector.apply(zero, True, False), zero)
    for i in range(10):
        assert detector.apply(low, True, i >= 2)[0, 1] > .3
    assert torch.equal(detector.apply(low, False, True), low)
    assert torch.equal(detector.apply(low, True, True), low)
    high = torch.tensor([[-20., 0., 0.]])
    torch.testing.assert_close(policy.weak_compensation(high), high, atol=.005, rtol=0.)


def test_new_sweep_covers_all_integer_loads_both_signs_and_varied_timing():
    assert set(range(1, 21)).issubset(SWEEP)
    assert {.05, .1, .15, .2, .25, .5, .75}.issubset(SWEEP)
    for n in SWEEP:
        a, t = command(f'touch{n}', 1234)
        b, u = command(f'back{n}', 1234)
        assert t == u == 25
        assert np.linalg.norm(a) == pytest.approx(n)
        np.testing.assert_allclose(a, -b)
    for axis in 'xyz':
        vec = command(f'high_{axis}', 1234)[0]
        assert vec['xyz'.index(axis)] == 20.
        np.testing.assert_array_equal(-vec, command(f'high_n{axis}', 1234)[0])
    assert travel_time('late20', 1234, [], 0.) is None
    probes = [command('sweep', s) for s in range(100)]
    assert all(0. < np.linalg.norm(f) <= 20. and 8 <= n <= 35 for f, n in probes)
    assert len({n for _, n in probes}) >= 15


def test_sustained_schedule_includes_zero_and_two_seconds():
    spans = policy.duration_ticks(torch.linspace(0., 1., 10001))
    assert set(spans.tolist()) == set(range(201))
    assert 18+int(spans.max())+34 <= policy.SUSTAIN_WINDOW
    assert seconds('random') == 'random'
    assert seconds('0.29') == 29
    assert seconds('0') == 0 and seconds('2') == 200
    for bad in ['-0.1', '0.001', '2.01', 'nan', 'inf']:
        with pytest.raises(argparse.ArgumentTypeError):
            seconds(bad)
    draws = [timing_ticks('random', s, 782) for s in range(2500)]
    assert set(draws) == set(range(201))
    assert draws != [timing_ticks('random', s, 783) for s in range(2500)]


@pytest.mark.parametrize('duration,onset', [(0, 0), (1, 0), (4, 7), (25, 30), (200, 200)])
def test_full_duration_with_delayed_onset_and_clean_release(duration, onset):
    env = SimpleNamespace(model=SimpleNamespace(body=lambda name: SimpleNamespace(id=0)),
                          data=SimpleNamespace(site_xpos=np.array([[.01, 0., .145]]),
                                               xipos=np.zeros((1, 3)), xfrc_applied=np.zeros((1, 6)),
                                               qvel=np.zeros(1)), surface=0., tip=0, dofs=[0], steps=0)
    tape = []
    def step(action):
        tape.append(env.data.xfrc_applied[0].copy())
        env.steps += 1
    env.step = step
    pulse = AuditPulse(env, 'touch20', 336015, [])
    clean = [env.data.site_xpos[0]]*(onset+duration+45)
    pulse.schedule(336015, clean, duration=duration, onset=onset)
    for _ in clean:
        pulse.step(None)
    result = pulse.metrics(clean, np.zeros(2))
    assert result['applied_ticks'] == result['requested_ticks'] == duration
    assert result['onset'] == (onset if duration else None)
    assert ('yield_50ms_mm' in result) == (duration >= 5)
    assert ('hold_drift_mm' in result) == (duration >= 50)
    expected = np.zeros_like(tape)
    expected[onset:onset+duration, :3] = command('touch20', 336015)[0]
    np.testing.assert_allclose(tape, expected)
    assert not env.data.xfrc_applied.any()


def test_touch_detection_and_bounded_recovery():
    k = torch.full((5,), 40.)
    response = policy.TransitResponse(k, touch=True)
    x = torch.zeros(5, 12)
    x[:, 2], x[:4, 7] = 2., 1.75
    force = torch.zeros(5, 3)
    force[:, 1] = torch.tensor([.4, 1., 2., 16., 2.])
    response.observe(x, force)
    assert not response.mix.any()
    for _ in range(30):
        response.observe(x, force)
    assert response.mix.tolist() == [0., 1., 1., 1., 0.]
    assert .016 < response.shift[1, 1] < response.shift[2, 1] < response.shift[3, 1] <= .045
    for _ in range(40):
        response.observe(x, torch.zeros_like(force))
    assert not response.mix.any() and response.shift.abs().max() < .0002
    q = torch.zeros(1, 7)
    # A large velocity change consistent with commanded motion has zero innovation.
    torch.testing.assert_close(measurements(q, q, q, q+1., q+1.)[:, -7:], q)


def test_touch_velocity_lead_is_selective_and_fades_earlier_near_cube():
    k = torch.full((2,), 40.)
    with pytest.raises(ValueError, match='touch'):
        policy.TransitResponse(k, responsive=True)
    regular = policy.TransitResponse(k, touch=True)
    quick = policy.TransitResponse(k, touch=True, responsive=True)
    x = torch.zeros(2, 12)
    x[:, 2] = torch.tensor([2., .55])
    x[:, 7] = 1.8
    force = torch.tensor([[2., 0., 0.], [2., 0., 0.]])
    raw, tilt = torch.zeros(2, 5), torch.ones(2)
    for _ in range(6):
        regular.observe(x, force)
        quick.observe(x, force)
    act, _ = quick.correct(x, raw, tilt, raw)
    slow, _ = regular.correct(x, raw, tilt, raw)
    assert act[0, 0] > slow[0, 0]
    assert 0 < act[1, 0] < act[0, 0] <= .025
    for _ in range(25):
        quick.observe(x, torch.zeros_like(force))
    assert quick.mix.tolist() == [1., 0.]
    for _ in range(10):
        quick.observe(x, torch.zeros_like(force))
    assert torch.equal(quick.correct(x, raw, tilt, raw)[0], raw)


def test_light_pairs_cancel_travel_and_exclude_incomplete_pushes():
    for pos, neg in [('touch1', 'back1'), ('light_x', 'light_nx'),
                     ('light_y', 'light_ny'), ('light_up', 'light_down')]:
        a, t = command(pos, 42)
        b, u = command(neg, 42)
        assert t == u == 25
        np.testing.assert_allclose(a, -b)
        assert np.linalg.norm(a) == pytest.approx(1. if pos == 'touch1' else 2.)
    a = dict(seed=1, case='touch2', onset=7, applied_ticks=25, force_xyz=[2., 0., 0.], local_yield_mm=74.)
    b = dict(a, case='back2', force_xyz=[-2., 0., 0.], local_yield_mm=-26.)
    assert paired_response([a, b])['touch2'] == dict(pairs=1, local_yield_mm=24.)
    assert not paired_response([a, dict(b, onset=9)])
    assert not paired_response([a, dict(b, applied_ticks=12)])


def test_airborne_yield_return_then_resume_without_opening_a_grasp():
    response = policy.TransitResponse(torch.full((4,), 400.))
    x = torch.zeros(4, 12)
    x[:, 0], x[:, 2], x[:3, 7] = 5., 2., 1.75  # far away, 140 mm high, last jaw closed
    force = torch.tensor([[10., 0., 0.], [0., 0., 10.], [0., 0., -10.], [0., 0., 10.]])
    raw = torch.tensor([[.018, .002, -.005, .02, -.2]]).repeat(4, 1)
    sample, tilt = torch.zeros_like(raw), torch.full((4,), .7)
    for tick in range(18):
        obs = response.observe(x, force)
        act, weight = response.correct(x, raw, tilt, sample)
        if tick == 0:
            assert torch.equal(act, raw)
    assert policy.network(axes=3, transit=True)(obs).shape == raw.shape
    assert act[0, 0] > 0 and act[1, 2] > 0 > act[2, 2]
    assert act[0, 2] == pytest.approx(0., abs=1e-6)
    assert torch.equal(act[3], raw[3]) and weight[3] == tilt[3]
    x[0, 0] -= .8
    for _ in range(15):
        response.observe(x, torch.zeros_like(force))
        act, _ = response.correct(x, raw, tilt, sample)
    assert act[0, 0] < 0  # recover locally before heading towards the block
    for _ in range(20):
        response.observe(x, torch.zeros_like(force))
        act, _ = response.correct(x, raw, tilt, sample)
    assert torch.equal(act, raw)


def test_random_time_and_3d_return_do_not_confuse_motion_with_recovery():
    trace = [np.array([.1, .1, .140])]*60+[np.array([.1, .1, .070])]*24
    starts = set()
    for seed in range(100):
        t = travel_time('travel', seed, trace, 0.)
        starts.add(t)
        assert 18 <= t <= 50
        assert t == travel_time('travel_down', seed, trace, 0.)
        assert 2 <= travel_time('depart', seed, trace, 0.) <= 8
        for case in ('depart', 'travel', 'anytime', 'descent', 'carry3d'):
            assert case in TRAVEL_CASES
            np.testing.assert_array_equal(command(case, seed)[0], command('random3d', seed)[0])
    assert len(starts) > 20
    assert local_recovery(trace, trace[0], 60) is None
    assert local_recovery(trace[60:64]+trace[:3], trace[0], 0) == pytest.approx(.07)


def test_surface_support_requires_current_visible_cube_and_consistent_depth():
    K = np.array([[480., 0., 50.], [0., 480., 50.], [0., 0., 1.]])
    transform = np.eye(4)
    transform[2, 3] = .50
    rgb = np.zeros((100, 100, 3), np.uint8)
    depth = np.full((100, 100), .48)
    depth[41:60, 41:60] = .32  # centre hidden by a closer object
    def blocked(*args):
        raise ValueError('occluded')
    tracker = object.__new__(SurfaceTracker)
    tracker.K, tracker.depth_support = K, blocked
    tracker.verify_track(transform, rgb, depth)
    assert tracker.support > 100
    for bad in (np.zeros_like(depth), np.full_like(depth, .65), np.full_like(depth, .33)):
        with pytest.raises(ValueError, match='occluded'):
            tracker.verify_track(transform, rgb, bad)
    assert surface_pixels(transform, rgb+200, depth, K) == 0
    misplaced = transform.copy()
    misplaced[0, 3] = .2
    assert surface_pixels(misplaced, rgb, depth, K) == 0
