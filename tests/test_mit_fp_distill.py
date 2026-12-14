"""TopCam distillation contracts. No camera, GPU, saved weights or live driver."""
import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('mujoco')
pytest.importorskip('gymnasium')
pytest.importorskip('scipy')

from sim.piper_fast_grasp.mit_fp_distill import labels, rollout
from sim.piper_fast_grasp.mit_fp_vision import SPLITS, motion_seed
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
    groups = [set(range(start, start+count)) for start, count in SPLITS.values()]
    assert len(set.union(*groups)) == sum(map(len, groups))
