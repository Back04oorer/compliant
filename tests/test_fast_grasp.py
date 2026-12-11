import numpy as np
import pytest

pytest.importorskip('gymnasium')
mujoco = pytest.importorskip('mujoco')
pytest.importorskip('cv2')

from sim.piper_fast_grasp.env import FastGraspEnv


def test_two_finger_alignment_is_symmetric_and_sensitive_to_yaw():
    env = FastGraspEnv()
    try:
        env.reset(seed=2)
        data = env.data
        for axis in (0, 1):
            data.qpos[env.fingers] = np.array([1, -1]) * (env.model.geom_size[env.box, axis] + .003)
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


def test_physical_lift_and_open_gripper_control():
    from sim.piper_fast_grasp.demo import rollout

    env = FastGraspEnv()
    try:
        first, _ = env.reset(seed=2)
        repeated, _ = env.reset(seed=2)
        np.testing.assert_array_equal(first, repeated)
        assert env.observation_space.contains(first)
        pick = rollout(env, 2)
        assert pick['success'] and pick['height_m'] >= .05 and pick['hold_s'] >= .25
        empty = rollout(env, 2, open_jaws=True)
        assert not empty['success'] and abs(empty['height_m']) < .001 and empty['time_s'] == 4.
        with pytest.raises(RuntimeError, match='reset'):
            env.step(np.zeros(5))
    finally:
        env.close()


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


def test_pose_policy_uses_simulation_state_and_needs_no_camera(monkeypatch):
    from contextlib import closing
    PPO = pytest.importorskip('stable_baselines3').PPO

    with closing(FastGraspEnv()) as env:
        monkeypatch.setattr(env, 'render', lambda: pytest.fail('Policy requested camera pixels'))
        obs, _ = env.reset(seed=2)
        assert obs.shape == (25,) and obs.dtype == np.float32
        np.testing.assert_allclose(obs[:7], env.data.joint('box_free').qpos)
        np.testing.assert_allclose(obs[7:14], env.data.qpos[env.qa])
        np.testing.assert_allclose(obs[14:21], env.data.qvel[env.dofs])
        np.testing.assert_allclose(obs[21:23], env.data.qpos[env.fingers])
        np.testing.assert_allclose(obs[23:], env.data.actuator_force[env.jaws])
        policy = PPO('MlpPolicy', env, device='cpu', n_steps=8, batch_size=8)
        action, _ = policy.predict(obs, deterministic=True)
        next_obs, *_ = env.step(action)
        np.testing.assert_allclose(next_obs[:7], env.data.joint('box_free').qpos)
        assert env.renderer is None


def test_lift20_requires_supported_grip_and_measures_acquisition_time():
    from contextlib import closing
    from sim.piper_fast_grasp.demo import geometry_actions
    from sim.piper_fast_grasp.env import Lift20Env

    with closing(Lift20Env()) as env:
        for open_jaws in (False, True):
            env.reset(seed=2)
            assert env.first_grasp_s is None
            for a in geometry_actions(env, open_jaws, raise_height=.24):
                _, _, term, trunc, info = env.step(a)
                if term or trunc:
                    break
            assert info['success'] == (not open_jaws)
            if open_jaws:
                assert info['first_grasp_s'] is None
            else:
                assert info['height_m'] >= .20 and info['hold_s'] >= .25
                assert 0 < info['first_grasp_s'] < info['elapsed_s']


def test_inner_pad_contact_rejects_back_tip_and_side_in_either_geom_order():
    from contextlib import closing
    from types import SimpleNamespace
    from sim.piper_fast_grasp.env import Lift20Env

    with closing(Lift20Env()) as env:
        env.reset(seed=2)
        for finger, site in enumerate(env.pad_sites):
            rot = env.data.site_xmat[site].reshape(3, 3)
            for finger_first in (True, False):
                for local, normal, expected in (
                    ([0, 0, 0], [0, 0, -1], True),
                    ([0, 0, .008], [0, 0, 1], False),
                    ([0, .009, 0], [0, 1, 0], False),
                    ([.013, .009, 0], [0, 0, -1], False),
                    ([0, -.02, 0], [0, 0, -1], False),
                ):
                    c = SimpleNamespace(geom1=env.pads[finger] if finger_first else env.box,
                                        pos=env.data.site_xpos[site] + rot @ local,
                                        frame=(1 if finger_first else -1) * (rot @ normal))
                    assert bool(env._on_inner_pad(finger, c)) == expected


@pytest.mark.parametrize('raise_height,expect_liftoff', [(0., False), (.24, True)])
def test_lift20_reward_clock_stops_at_first_liftoff(raise_height, expect_liftoff):
    from contextlib import closing
    from sim.piper_fast_grasp.demo import geometry_actions
    from sim.piper_fast_grasp.env import Lift20Env

    with closing(Lift20Env()) as env:
        env.reset(seed=2)
        initial_reach = env.previous_reach
        total = 0.
        for action in geometry_actions(env, False, raise_height=raise_height):
            _, reward, done, truncated, info = env.step(action)
            total += reward
            lift_time = info['first_liftoff_s']
            charged = info['elapsed_s'] if lift_time is None else lift_time
            expected = (env.previous_reach - initial_reach + env.previous_height
                        + .05 * (info['first_grasp_s'] is not None) + .20 * (lift_time is not None)
                        - .25 * charged + 2.25 * info['success'] - 3 * info['lost'])
            assert total == pytest.approx(expected)
            if done or truncated:
                break
        assert info['first_grasp_s'] is not None
        assert (lift_time is not None) == expect_liftoff
        if expect_liftoff:
            assert info['first_grasp_s'] < lift_time < info['elapsed_s']
        env.reset(seed=2)
        assert env.first_liftoff_s is None and env.first_grasp_s is None
