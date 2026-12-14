"""TopCam distillation contracts. No camera, GPU, saved weights or live driver."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('mujoco')
pytest.importorskip('gymnasium')
pytest.importorskip('scipy')

from sim.piper_fast_grasp.mit_fp_distill import labels, rollout
from sim.piper_fast_grasp.mit_fp_vision import TRACKING_SPLITS, motion_seed
from sim.piper_fast_grasp.mit_student import MitStudent, TOPCAM_SCENE, network
from sim.piper_fast_grasp.mit_trial_eval import trial_episode
from sim.piper_fast_grasp.train_mit_student import Plant


@pytest.fixture
def scene(tmp_path):
    config = tmp_path/'gripper.json'
    config.write_text('{"simulated_amplitude": 10}')
    env = Plant(100, TOPCAM_SCENE, gripper_config=config)
    env.reset(seed=310000)
    actor = network()
    for param in actor.parameters():
        param.data.zero_()
    return env, actor


def test_teacher_and_learner_pair_same_states_with_different_object_poses(scene):
    env, actor = scene
    env.episode_steps = 3
    truth = env.seen.copy()
    estimate = truth.copy()
    estimate[0] += .003
    estimate[3:] = [1., 0., 0., 0.]
    row = dict(seed=310000, truth=truth, estimate=estimate)
    # Identical constant actions give the same trajectories regardless of who drives.
    _, demo = rollout(env, row, actor, True, True)
    _, dagger = rollout(env, row, actor, False, True)
    assert demo.shape == (3, 2, 12)
    np.testing.assert_array_equal(demo, dagger)
    student, teacher = demo[:, 0], demo[:, 1]
    np.testing.assert_allclose(student[:, 0]-teacher[:, 0], .1, atol=2e-6)
    np.testing.assert_allclose(student[:, 10]-teacher[:, 10], .06, atol=2e-6)
    assert not np.allclose(student[:, 6], teacher[:, 6])
    np.testing.assert_array_equal(student[:, 2:6], teacher[:, 2:6])
    np.testing.assert_array_equal(student[:, 7:10], teacher[:, 7:10])
    x, y = labels(lambda obs: obs[:, :5], torch.from_numpy(demo))
    np.testing.assert_array_equal(x.numpy(), student)
    np.testing.assert_array_equal(y.numpy(), teacher[:, :5])


def test_failed_perception_never_uses_teacher_pose(scene):
    env, actor = scene
    row = dict(seed=310000, truth=env.seen, failure='no mask')
    for oracle, collect in ((False, False), (True, True), (False, True)):
        result, pairs = rollout(env, row, actor, oracle, collect)
        assert not result['started'] and result['error'] == 'no mask' and pairs is None


def test_tracking_dropout_keeps_last_target_then_times_out(scene):
    env, actor = scene
    samples = []
    def camera(i):
        samples.append(i)
        if i == 0:
            return np.r_[env.layout_center, .022, 1., 0., 0., 0.]
        return None
    report = trial_episode(env, MitStudent(actor, env), dict(seed=310000), camera=camera)
    assert samples[:5] == [0, 4, 7, 10, 14]
    assert report['started'] and not report['success'] and '150 ms' in report['error']
    assert env.steps < 21


def test_motion_prior_uses_camera_coordinates_and_preserves_validated_seed():
    base_from_camera = np.array([[0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]])
    previous = torch.eye(4)[None]
    delta = np.array([.001, .003, .04])
    guess = motion_seed(previous, base_from_camera, delta, .04)
    np.testing.assert_allclose(guess[0, :3, 3], [-.04, .001, -.003])
    torch.testing.assert_close(previous, torch.eye(4)[None])
    assert motion_seed(previous, base_from_camera, -delta, .04) is previous
    assert motion_seed(previous, base_from_camera, delta, .076) is previous


def test_split_seeds_are_disjoint():
    groups = [set(range(start, start+count)) for start, count in TRACKING_SPLITS.values()]
    assert len(set.union(*groups)) == sum(map(len, groups))


def test_wide_checkpoint_controls_reset_and_inference(tmp_path, scene):
    from sim.piper_fast_grasp.mit_student import load
    from sim.piper_fast_grasp.mit_ppo import export
    env, actor = scene
    file = tmp_path/'wide.pt'
    torch.save(export(actor, 25, 100, TOPCAM_SCENE, wide=True), file)
    wide = load(file)
    live = MitStudent(wide)
    assert live.fast_close
    np.testing.assert_allclose(live.env.layout_half_span, [.15, .15])
    np.testing.assert_allclose(env.layout_half_span, [.025, .045])
    MitStudent(wide, env)
    for sign in (-1, 1):
        xy = env.layout_center + sign*env.layout_half_span
        assert np.all(env.xy_min < xy) and np.all(xy < env.xy_max)
    env.reset(seed=310000)
    sample = env.seen.copy()
    assert np.any(abs(sample[:2]-env.layout_center) > [.025, .045])
    env.episode_steps = 2
    result, pairs = rollout(env, dict(seed=310000, truth=sample, estimate=sample), wide, True, True)
    assert result['started'] and len(pairs) == 2


def test_centered_checkpoint_preserves_xy_features_and_moves_capture(tmp_path, scene):
    from sim.piper_fast_grasp.mit_student import load, wide_workspace
    from sim.piper_fast_grasp.mit_ppo import export

    env, actor = scene
    file = tmp_path/'centered.pt'
    payload = export(actor, 0, 100, TOPCAM_SCENE, centered=True)
    torch.save(payload, file)
    policy = load(file)
    ctrl = MitStudent(policy, env)
    assert ctrl.fast_close
    np.testing.assert_allclose(ctrl.center, [-.44, -.018])
    np.testing.assert_allclose(env.layout_center, [-.410, .018])
    np.testing.assert_allclose(env.layout_half_span, [.10, .15])
    env.reset(seed=310000)
    sample = env.seen.copy()
    wide_workspace(env)
    np.testing.assert_allclose(env.layout_center, [-.44, -.018])
    env.episode_steps = 2
    result, pairs = rollout(env, dict(seed=310000, truth=sample, estimate=sample), policy, True, True)
    assert result['started'] and len(pairs) == 2
    np.testing.assert_allclose(pairs[0, 0, -2:], (sample[:2] - ctrl.center)/.05, atol=1e-6)
    torch.save(dict(payload, workspace_center_m=(-.44, -.018)), file)
    with pytest.raises(ValueError, match='中心'):
        load(file)


def test_lift_feedback_requires_explicit_matching_profile(tmp_path, scene):
    from sim.piper_fast_grasp.mit_student import TOPCAM_LIFT, load
    from sim.piper_fast_grasp.mit_ppo import export

    env, actor = scene
    path = tmp_path/'lift.pt'
    payload = export(actor, 0, 100, TOPCAM_SCENE, centered=True)
    torch.save(payload, path)
    baseline = MitStudent(load(path), env)
    assert baseline.actor.lift_feedback is None
    payload['lift_feedback'] = TOPCAM_LIFT
    torch.save(payload, path)
    candidate = MitStudent(load(path), env)
    state = SimpleNamespace(q=env.q, width=.076)
    np.testing.assert_array_equal(candidate.predict(state, env.seen)[1], baseline.predict(state, env.seen)[1])
    for ctrl in (baseline, candidate):
        ctrl.accept()
        # Simulate a completed descent in the accepted history.
        ctrl.progress = replace(ctrl.progress, min_height=.02)
    assert np.any(candidate.predict(state, env.seen)[0][:3] != baseline.predict(state, env.seen)[0][:3])
    for changes in (dict(control_hz=50), dict(workspace_m=.30), dict(lift_feedback='unknown')):
        torch.save(dict(payload, **changes), path)
        with pytest.raises(ValueError, match='抬升反馈'):
            load(path)


def test_delayed_gripper_queue_resets_between_layouts(scene):
    env, _ = scene
    env.delayed_gripper()
    for seed in (1, 2):
        env.reset(seed=seed)
        env.target[7] = .060
        assert [env.jaw_goal() for _ in range(3)] == [.038, .038, .030]
    np.testing.assert_allclose(env.model.actuator_biasprm[env.jaws, 2], -140.4)
