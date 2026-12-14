"""Contracts for PPO trained from scratch, independent of saved students and hardware."""
import os
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def ppo():
    for name in ('torch', 'mujoco', 'gymnasium', 'scipy'):
        pytest.importorskip(name)
    from sim.piper_fast_grasp import mit_ppo
    return mit_ppo


def test_gae_stops_at_every_terminal(ppo):
    r = np.array([0., 2., -2., 100.])
    v = np.array([.3, .7, .2, 13.])
    ends = np.array([False, True, True, True])
    adv = ppo.advantages(r, v, ends)
    np.testing.assert_allclose(adv, [ppo.GAMMA*(.7+ppo.LAMBDA*1.3)-.3, 1.3, -2.2, 87.])


def test_reward_times_success_and_rejects_failure(ppo):
    assert ppo.reward(0, 1, 2., True, False) > ppo.reward(0, 1, 2.001, True, False)
    assert ppo.reward(0, 1, 1., True, True) < ppo.reward(0, 1, 1., False, False)
    assert ppo.reward(0, 1, 1., False, False) > ppo.reward(0, 0, 1., False, False)


def test_pad_score_uses_the_finger_frame(ppo):
    axes = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
    assert ppo.pad_score(np.array([0., 0., -.014]), axes) == 1.
    assert ppo.pad_score(np.array([0., .012, -.014]), axes) < .5
    assert ppo.pad_score(np.array([0., 0., -.006]), axes) < .5


def test_path_cost_penalizes_a_low_offset_segment_without_changing_it(ppo):
    pose = np.array([0., 0., .02])
    tips = np.array([[.06, 0., .12], [.04, 0., .025]])
    original = tips.copy()
    assert ppo.path_cost(tips, pose) > .9
    np.testing.assert_array_equal(tips, original)
    tips[:, 0] = 0.
    assert ppo.path_cost(tips, pose) < .01


def test_ppo_export_matches_sampler_and_mit_runtime(ppo, tmp_path):
    import torch
    from sim.piper_fast_grasp.mit_student import load
    actor = ppo.network()
    path = tmp_path/'student.pt'
    ppo.save(path, ppo.export(actor, 17, 100))
    policy = load(path)
    assert policy.control_hz == 100
    inputs = torch.randn(10, ppo.FEATURES)
    sampler = ppo.Gaussian([p.detach().numpy() for p in actor.parameters()],
                           np.zeros((10, 5), dtype=np.float32))
    torch.testing.assert_close(policy(inputs), torch.stack([sampler(x) for x in inputs]))
    torch.testing.assert_close(policy(inputs), actor(inputs)*torch.tensor(ppo.UNITS))
    torch.testing.assert_close(ppo.ppo_actor(path)(inputs), actor(inputs))
    legacy = ppo.export(actor, 17)
    legacy.pop('algorithm')
    legacy.pop('control_hz')
    legacy.pop('scene_name')
    legacy.pop('gravity_compensated')
    ppo.save(path, legacy)
    restored = load(path)
    assert restored.control_hz == 50 and restored.scene_name == ppo.DEFAULT_SCENE
    with pytest.raises(ValueError, match='PPO checkpoint'):
        ppo.ppo_actor(path)


def test_topcam_checkpoint_selects_geometry_and_rejects_other_scene(ppo, tmp_path, monkeypatch):
    from sim.piper_fast_grasp import mit_student as mit
    from sim.piper_fast_grasp.train_mit_student import audit_groups

    path = tmp_path/'student.pt'
    saved = ppo.export(ppo.network(), 0, 100, mit.TOPCAM_SCENE)
    ppo.save(path, saved)
    actor = mit.load(path)
    ctrl = mit.MitStudent(actor)
    assert (ctrl.scene_name, ctrl.control_hz) == (mit.TOPCAM_SCENE, 100)
    np.testing.assert_allclose(ctrl.env.layout_center, [-.440, -.018])
    assert ctrl.env.surface == pytest.approx(.002)
    groups = audit_groups(actor.scene_name, tmp_path)
    assert [group[0]['seed'] for _, group in groups] == [214000, 215000]
    with pytest.raises(ValueError, match='another scene'):
        ppo.ppo_actor(path, ppo.DEFAULT_SCENE)
    gripper = tmp_path/'gripper.json'
    gripper.write_text('{"simulated_amplitude": 10}')
    monkeypatch.setattr(ppo.Plant, 'gripper_config', gripper)
    with pytest.raises(ValueError, match='场景'):
        mit.MitStudent(actor, ppo.Plant(100))
    ppo.save(path, dict(saved, gravity_compensated=False))
    with pytest.raises(ValueError, match='重力补偿'):
        mit.load(path)
    saved['scene_name'] = ppo.DEFAULT_SCENE
    ppo.save(path, saved)
    with pytest.raises(ValueError, match='场景'):
        mit.load(path)


@pytest.mark.parametrize('mode,center,half_span', [
    ('--wide', [-.44, -.018], [.15, .15]),
    ('--centered', [-.41, .018], [.10, .15]),
])
def test_wide_cli_reaches_both_samplers(ppo, tmp_path, monkeypatch, mode, center, half_span):
    import json
    import sys
    from contextlib import nullcontext

    fit, gripper = tmp_path/'fit.json', tmp_path/'jaw.json'
    fit.write_text(json.dumps(dict(parameters=dict(kp=[150]*7, kv=[16]*7, armature=[.15]*7,
                                                   frictionloss=[.1]*7, delay_ms=0.))))
    gripper.write_text('{"simulated_amplitude": 10}')
    monkeypatch.setattr(ppo.Plant, 'gripper_config', gripper)
    monkeypatch.setattr(ppo, 'FIT_SHA256', ppo.digest(fit))
    monkeypatch.setattr(sys, 'argv', ['mit_ppo', '--scene', ppo.TOPCAM_SCENE, '--control-hz', '100',
                                      mode, '--mix-stress', '--output', str(tmp_path/'job'),
                                      '--fit', str(fit), '--gripper', str(gripper)])

    def pool(workers, *, initializer, initargs, mp_context):
        initializer(*initargs)
        return nullcontext()

    monkeypatch.setattr(ppo, 'ProcessPoolExecutor', pool)
    monkeypatch.setattr(ppo, 'train', lambda *args: None)
    monkeypatch.setattr(ppo, 'record_run', lambda *args: nullcontext())
    ppo.main()
    for env in (ppo.env, ppo.stress_env):
        assert env.wide
        np.testing.assert_allclose(env.layout_center, center)
        np.testing.assert_allclose(env.layout_half_span, half_span)
        offsets = []
        for seed in range(12):
            env.reset(seed=seed, options={'layout_scale': 1.})
            offsets.append(env.initial_box_xy_yaw[:2] - env.layout_center)
        assert (np.abs(offsets) <= half_span).all()
        assert (np.ptp(offsets, axis=0) > 1.2*np.array(half_span)).all()
    assert ppo.env.jaw_delay == 0 and ppo.stress_env.jaw_delay == 2


def test_topcam_mit_gravity_and_descent(ppo, tmp_path, monkeypatch):
    from sim.piper_fast_grasp import mit_student as mit
    from types import SimpleNamespace
    import torch

    gripper = tmp_path/'gripper.json'
    gripper.write_text('{"simulated_amplitude": 10}')
    monkeypatch.setattr(ppo.Plant, 'gripper_config', gripper)
    env = ppo.Plant(100, mit.TOPCAM_SCENE)
    env.reset(seed=7, options={'layout_scale': 0.})
    model, data = env.model, env.data
    assert model.body_gravcomp[env.box_body] == 0.
    assert model.body_mass[env.box_body] == pytest.approx(.055)
    assert np.all(model.body_gravcomp[model.dof_bodyid[env.dofs]] == 1.)
    np.testing.assert_allclose(data.qfrc_gravcomp[env.dofs], data.qfrc_bias[env.dofs], atol=1e-6)
    ctrl = mit.MitStudent(lambda _: torch.tensor([0., 0., -.025, 0., .52]), env)
    pose = np.r_[env.layout_center, .022, 1., 0., 0., 0.]
    for _ in range(48):
        state = SimpleNamespace(q=env.q, width=env.width)
        action, desired, tips = ctrl.predict(state, pose)
        np.testing.assert_array_equal(ctrl.features[-2:], np.zeros(2))
        env.target = desired
        ctrl.accept()
        env.step(action)
        np.testing.assert_array_equal(data.ctrl[env.arm], desired[:7])
    assert tips[0, 2]-env.surface < .08
    assert not env.table_touch


def test_ppo_uses_only_own_exploration(ppo, tmp_path, monkeypatch):
    from sim.piper_fast_grasp import train_mit_student as old
    import torch
    gripper = tmp_path/'gripper.json'
    gripper.write_text('{"simulated_amplitude": 10}')
    monkeypatch.setattr(old, 'teacher', lambda *a: pytest.fail('no demonstration labels'))
    monkeypatch.setattr(torch, 'load', lambda *a, **kw: pytest.fail('no warm start'))
    monkeypatch.setattr(ppo.Plant, 'gripper_config', gripper)
    ppo.initialize(gripper, dict(kp=[150]*7, kv=[16]*7, armature=[.15]*7,
                                 frictionloss=[.1]*7, delay_ms=0.))
    actor = ppo.network()
    critic = torch.nn.Linear(ppo.FEATURES, 1)
    torch.nn.init.zeros_(actor[-1].weight)
    torch.nn.init.zeros_(actor[-1].bias)
    std = np.array(ppo.NOISE, dtype=np.float32)
    weights = [p.detach().numpy() for p in actor.parameters()]
    batch = [ppo.episode((k, weights, std, 12, 1., 1., False)) for k in (1, 2)]
    assert np.abs(batch[0][1]-batch[0][2]).max() > 0.
    steps, kl, _ = ppo.update(batch, actor, critic, std, torch.optim.Adam(actor.parameters()),
                              torch.optim.Adam(critic.parameters()), 2)
    assert steps == 24 and 0 < kl < 1
    assert actor[-1].weight.abs().max() > 0


@pytest.mark.parametrize('hz', [50, 100])
def test_control_clock_and_camera(ppo, tmp_path, monkeypatch, hz):
    gripper = tmp_path/'gripper.json'
    gripper.write_text('{"simulated_amplitude": 10}')
    monkeypatch.setattr(ppo.Plant, 'gripper_config', gripper)
    plant = ppo.Plant(hz)
    plant.reset(seed=271)
    assert plant.episode_steps == 9*hz
    assert plant.metadata['render_fps'] == hz
    assert sum(plant.new_camera_frame(i) for i in range(hz)) == 30
    start = plant.data.time
    plant.step(np.zeros(5))
    assert plant.data.time-start == pytest.approx(1./hz)
    assert len(plant.samples) == 1000//hz
    actor = ppo.network()
    actor.control_hz = 150-hz
    with pytest.raises(ValueError, match='频率'):
        ppo.MitStudent(actor, plant)


@pytest.mark.skipif('MIT_PPO_STEP' not in os.environ, reason='optional native sampling library')
@pytest.mark.parametrize('hz,scene,stress', [(50, 'd435-right-cube', False), (100, 'd435-right-cube', False),
                                             (100, 'd435-right-20261214', False), (50, 'd435-right-cube', True),
                                             (100, 'd435-right-20261214', True)])
def test_native_physics_matches_plant(ppo, tmp_path, monkeypatch, hz, scene, stress):
    gripper = tmp_path/'gripper.json'
    gripper.write_text('{"simulated_amplitude": 10}')
    monkeypatch.setattr(ppo.Plant, 'gripper_config', gripper)
    plant, sampler = (ppo.StressPlant, ppo.StressSampler) if stress else (ppo.Plant, ppo.Sampler)
    python, native = plant(hz, scene), sampler(Path(os.environ['MIT_PPO_STEP']), hz, scene)
    for e in (python, native):
        e.reset(seed=271)
    rng = np.random.default_rng(33)
    for _ in range(24):
        target = python.target + rng.uniform(-.003, .003, 8)
        for e in (python, native):
            e.target = target
            e.step(np.zeros(5))
        np.testing.assert_array_equal(python.data.qpos, native.data.qpos)
        np.testing.assert_array_equal(python.data.qvel, native.data.qvel)
        np.testing.assert_array_equal(python.data.ctrl, native.data.ctrl)
        assert python.top_touch == native.top_touch and python.table_touch == native.table_touch
        assert python.finish_s == native.finish_s


def test_stress_uses_matched_layouts_and_quantized_feedback(ppo, tmp_path, monkeypatch):
    from sim.piper_fast_grasp.mit_student import TOPCAM_SCENE
    gripper = tmp_path/'gripper.json'
    gripper.write_text('{"simulated_amplitude": 10}')
    monkeypatch.setattr(ppo.Plant, 'gripper_config', gripper)
    nominal, stress = ppo.Plant(100, TOPCAM_SCENE), ppo.StressPlant(100, TOPCAM_SCENE)
    for e in (nominal, stress):
        e.reset(seed=213006)
    np.testing.assert_array_equal(nominal.initial_box_xy_yaw, stress.initial_box_xy_yaw)
    np.testing.assert_array_equal(nominal.bias, stress.bias)
    assert not np.array_equal(nominal.q, stress.q)
    q, width = stress.feedback()
    np.testing.assert_allclose(np.rad2deg(q), np.round(np.rad2deg(stress.q), 3))
    assert width == round(stress.width, 6)
    previous = stress.q.copy()
    new = previous+.02
    stress._action_goal(np.zeros(5))
    for tick in range(10):
        stress._arm_control(new)
        actual = stress.data.ctrl[stress.arm]
        if tick < 5:
            np.testing.assert_array_equal(actual, previous)
        else:
            np.testing.assert_allclose(actual, new, rtol=0, atol=25./65535)


def test_mixed_refinement_validates_each_seed_in_both_conditions(ppo, tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from sim.piper_fast_grasp.mit_student import TOPCAM_SCENE

    gripper = tmp_path/'gripper.json'
    gripper.write_text('{"simulated_amplitude": 10}')
    monkeypatch.setattr(ppo.Plant, 'gripper_config', gripper)
    fit = dict(kp=[150]*7, kv=[16]*7, armature=[.15]*7, frictionloss=[.1]*7, delay_ms=0.)
    ppo.initialize(gripper, fit, control_hz=100, scene_name=TOPCAM_SCENE, mix_stress=True)
    checkpoint = tmp_path/'parent.pt'
    ppo.save(checkpoint, ppo.export(ppo.network(), 0, 100, TOPCAM_SCENE))
    calls = []
    run = ppo.episode

    def track(job, stress=False):
        calls.append((job[0], stress))
        return run(job, stress)

    monkeypatch.setattr(ppo, 'episode', track)
    cfg = dict(seed=7, refine_ppo=checkpoint, refine_std=.065, mix_stress=True,
               scene=TOPCAM_SCENE, scene_sha256=ppo.digest(ppo.MIT_SCENES[TOPCAM_SCENE]),
               control_hz=100, lr=.0005, episodes=2, validation=2, eval_every=1, horizon=4,
               steps=1, epochs=1, gamma=.99, gae_lambda=.95)
    ppo.train(SimpleNamespace(map=map), cfg, tmp_path)
    assert calls == [(700000, False), (700001, True), (212000, False), (212001, False),
                     (212000, True), (212001, True)]
    assert json.loads((tmp_path/'metrics.jsonl').read_text())['noise'] == .065
    val = json.loads((tmp_path/'selection.json').read_text())
    assert val['success'] == (val['nominal_success']+val['stress_success'])/2
