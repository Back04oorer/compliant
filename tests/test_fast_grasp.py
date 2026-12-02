import numpy as np
import pytest

pytest.importorskip('gymnasium')
mujoco = pytest.importorskip('mujoco')
pytest.importorskip('cv2')

from sim.piper_fast_grasp.env import FastGraspEnv, SCENE


@pytest.mark.skipif(not (SCENE / 'mujoco/physics_nominal.xml').exists(),
                    reason='requires the reconstructed v29 scene')
def test_two_finger_alignment_is_symmetric_and_sensitive_to_yaw():
    env = FastGraspEnv()
    try:
        env.reset(seed=2)
        data = env.data
        for axis in (0, 1):
            data.qpos[env.fingers] = env.model.geom_size[env.box, axis] + .003
            mujoco.mj_forward(env.model, data)
            p, q = data.site_xpos[env.pad_sites]
            center = (p + q) / 2
            direction = p - q
            yaw = np.arctan2(direction[1], direction[0]) - axis*np.pi/2
            errors = []
            for offset in (0., np.pi, np.pi/4):
                pose = data.joint('box_free').qpos
                pose[:3] = center
                theta = (yaw + offset) / 2
                pose[3:] = [np.cos(theta), 0., 0., np.sin(theta)]
                mujoco.mj_forward(env.model, data)
                errors.append(env._alignment_error())
            assert max(errors[:2]) < .0002
            assert errors[2] > .01
    finally:
        env.close()


@pytest.mark.skipif(not (SCENE / 'mujoco/physics_nominal.xml').exists(),
                    reason='requires the reconstructed v29 scene')
def test_physical_lift_and_open_gripper_control():
    from sim.piper_fast_grasp.demo import rollout

    env = FastGraspEnv()
    try:
        first, _ = env.reset(seed=2)
        repeated, _ = env.reset(seed=2)
        for key in first:
            np.testing.assert_array_equal(first[key], repeated[key])
        assert env.observation_space.contains(first)
        pick = rollout(env, 2)
        assert pick['success'] and pick['height_m'] >= .05 and pick['hold_s'] >= .25
        empty = rollout(env, 2, open_jaws=True)
        assert not empty['success'] and abs(empty['height_m']) < .001 and empty['time_s'] == 4.
        with pytest.raises(RuntimeError, match='reset'):
            env.step(np.zeros(5))
    finally:
        env.close()


@pytest.mark.skipif(not (SCENE / 'mujoco/physics_nominal.xml').exists(),
                    reason='requires the reconstructed v29 scene')
def test_replay_uses_original_layout_and_actions():
    from contextlib import closing
    from sim.piper_fast_grasp.demo import geometry_actions, rollout

    with closing(FastGraspEnv()) as env:
        env.reset(seed=9)
        actions = []
        for action in geometry_actions(env, False):
            actions.append(action.astype(np.float32))
            _, _, term, trunc, info = env.step(actions[-1])
            if term or trunc:
                break
        recording = dict(box_xy_yaw=info['initial_box_xy_yaw'], actions=np.array(actions))
        result = rollout(env, 185, recorded=recording)
        assert result['success'] and result['touched_both']
        assert result['best_alignment_m'] == pytest.approx(info['best_alignment_m'], abs=1e-10)
        assert result['hold_s'] == info['hold_s']
        with pytest.raises(ValueError, match='ended before'):
            rollout(env, None, recorded=dict(recording, actions=actions[:-1]))


def test_rollout_ranking_prefers_success_then_speed_and_physical_progress():
    pytest.importorskip('stable_baselines3')
    from sim.piper_fast_grasp.best_rollouts import grasp_rank

    miss = dict(success=False, steps=200, best_lift_m=0., touched_both=False,
                best_alignment_m=.003, reward=1.)
    touch = dict(miss, touched_both=True, best_alignment_m=.02)
    lift = dict(touch, best_lift_m=.012, reward=-1.)
    success = dict(lift, success=True, steps=100, best_lift_m=.05)
    fast = dict(success, steps=90, reward=-2.)
    assert sorted([lift, fast, miss, success, touch], key=grasp_rank, reverse=True) == [
        fast, success, lift, touch, miss]


def test_drift_actor_cannot_see_box_pose_but_value_depends_on_it():
    torch = pytest.importorskip('torch')
    pytest.importorskip('stable_baselines3')
    from gymnasium import spaces
    from sim.piper_fast_grasp.drift import DriftPolicy

    obs_space = spaces.Dict({k: spaces.Box(-np.inf, np.inf, shape, np.float32) for k, shape in
                             [('proprio', (16,)), ('box_pose', (7,)), ('patches', (80, 16))]})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(18)
        policy = DriftPolicy(obs_space, spaces.Box(-1., 1., (5,), np.float32), lambda _: .0003)
        obs = {k: torch.randn(1, *space.shape) for k, space in obs_space.spaces.items()}
        changed = dict(obs, box_pose=obs['box_pose'] + 1)
        a, v, logp = policy(obs, deterministic=True)
        b, w, logq = policy(changed, deterministic=True)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(logp, logq, rtol=0, atol=0)
        assert (v-w).abs().item() > 1e-5
        torch.testing.assert_close(policy.predict_values(changed), w)
        _, train_logp, _ = policy.evaluate_actions(changed, a)
        torch.testing.assert_close(train_logp, logp)
        visual = {k: t for k, t in obs.items() if k != 'box_pose'}
        torch.testing.assert_close(policy.get_distribution(visual).mode(), a)
