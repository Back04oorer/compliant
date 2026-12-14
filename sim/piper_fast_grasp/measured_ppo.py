"""CPU MuJoCo PPO for the right cube, using the deployment IK and command limiter."""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch

from .env import ROOT, VerticalLift20Env
from .gpu_policy import load_actor
from .measured_control import HOLD_SECONDS, LIFT_HEIGHT, PERIOD, measured_waypoint, slew
from .model import D435_CUBE


class MeasuredCubeEnv(VerticalLift20Env):
    scene = D435_CUBE
    lift_target = LIFT_HEIGHT
    hold_seconds = HOLD_SECONDS
    episode_steps = 600
    gripper_config = ROOT/'config/student_right_gripper.json'

    def __init__(self):
        super().__init__(scene=self.scene)
        self.force_scale = json.loads(self.gripper_config.read_text())['simulated_amplitude']

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        opening = self.data.qpos[self.fingers[0]] - self.data.qpos[self.fingers[1]]
        self.target = np.r_[self.data.qpos[self.qa], opening]
        self.velocity = np.zeros(8)
        return obs, info

    def _observe(self):
        obs = super()._observe()
        if self.new_camera_frame(self.steps):
            self.seen = obs[:7].copy()
        obs[:7] = self.seen
        half_width = (obs[21]-obs[22])/2
        force = min(self.force_scale, max(abs(obs[23:])))
        obs[21:] = [half_width, -half_width, -force, force]
        return obs

    def new_camera_frame(self, step):
        return step == 0 or step*30//self.control_hz != (step-1)*30//self.control_hz

    def _action_goal(self, action):
        d = self.data
        width = d.qpos[self.fingers[0]] - d.qpos[self.fingers[1]]
        desired, _ = measured_waypoint(self, action, d.qpos[self.qa], width)
        self.target, self.velocity = slew(desired, self.target, self.velocity, PERIOD)
        self.reference.qpos[self.qa] = self.target[:7]
        self.jaw_target = self.target[7]/2
        return self.jaw_target


class GraspStartEnv(MeasuredCubeEnv):
    """Start some PPO segments at grasps reached by a frozen parent in this scene."""
    def __init__(self, parent):
        super().__init__()
        self.parent = load_actor(parent).eval()

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        if self.np_random.random() < .5:
            for _ in range(300):
                action = self.parent.predict(obs)[0]
                obs, _, terminated, truncated, _ = self.step(action)
                if terminated or truncated:
                    break
                if self.first_grasp_s is not None and self.grip_duration >= .06:
                    return obs, info
            return super().reset()
        return obs, info


def evaluate(env, policy, seed, layout=None, trace=None):
    obs, _ = env.reset(seed=seed, options={'box_xy_yaw': layout} if layout is not None else None)
    peak_hold = 0.
    frames = []
    while not env.done:
        action = policy.predict(obs, deterministic=True)[0]
        obs, _, _, _, info = env.step(action)
        peak_hold = max(peak_hold, info['hold_s'])
        if trace is not None:
            frames.append(env.data.qpos.copy())
    if trace is not None:
        np.savez_compressed(trace, qpos=np.stack(frames), dt=PERIOD)
    return dict(seed=seed, layout=env.initial_box_xy_yaw, success=bool(info['success']),
                secure_peak_m=info['best_lift_m'], max_hold_s=peak_hold,
                grasp_s=info['first_grasp_s'], liftoff_s=info['first_liftoff_s'], steps=env.steps)


def main():
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--layout', type=Path, required=True)
    parser.add_argument('--envs', type=int, default=12)
    parser.add_argument('--rounds', type=int, default=8)
    parser.add_argument('--grasp-starts', action='store_true',
                        help='Use parent roll-ins in half of training resets; always evaluate from home')
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    args = parser.parse_args()
    if args.envs < 1 or args.rounds < 1 or not 0 < args.learning_rate < 1:
        parser.error('Use positive --envs and --rounds, and a learning rate between zero and one')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    layout = json.loads(args.layout.read_text())['xy_yaw']
    def save(name, data):
        (out/name).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    torch.set_num_threads(1)
    factory = partial(GraspStartEnv, args.parent) if args.grasp_starts else MeasuredCubeEnv
    vec = SubprocVecEnv([factory]*args.envs, start_method='fork')
    env = MeasuredCubeEnv()
    try:
        model = PPO('MlpPolicy', vec, seed=73, device='cpu', use_sde=True, sde_sample_freq=8,
                    n_steps=256, batch_size=256, n_epochs=4, gamma=.995, gae_lambda=.95,
                    learning_rate=args.learning_rate, policy_kwargs=dict(log_std_init=-2.8))
        parent = load_actor(args.parent)
        model.policy.load_state_dict(parent.state_dict())
        with torch.no_grad():
            model.policy.log_std.fill_(-2.8)
        seeds = [73101, 73102, 73103]
        save('config.json', dict(parent=str(args.parent), pose_hz=30, control_hz=50,
             controller='measured IK + deployment slew', scene=str(D435_CUBE), reward=env.reward_name,
             lift_m=env.lift_target, hold_s=env.hold_seconds, horizon_s=env.episode_steps*PERIOD,
             seed=73, validation=seeds, heldout=list(range(89201,89209)), layout_source=str(args.layout),
             grasp_starts=args.grasp_starts, learning_rate=args.learning_rate, envs=args.envs, rollout_steps=256, rounds=args.rounds, solver_noslip=env.model.opt.noslip_iterations))
        save('baseline.json', [evaluate(env, model, 123000, layout)])
        best = None
        for i in range(args.rounds):
            model.learn(total_timesteps=vec.num_envs*256, reset_num_timesteps=False)
            rows = [evaluate(env, model, k) for k in seeds]
            score = (sum(r['success'] for r in rows), sum(r['max_hold_s'] for r in rows),
                     sum(r['secure_peak_m'] for r in rows), sum(r['grasp_s'] is not None for r in rows))
            save(f'validation_{i+1}.json', rows)
            print('PPO', model.num_timesteps, 'validation', score, flush=True)
            if best is None or score > best:
                best = score
                checkpoint = dict(policy=model.policy.state_dict(), steps=parent.num_timesteps+model.num_timesteps,
                                  lift_goal=(LIFT_HEIGHT, HOLD_SECONDS))
                tmp = out/'student.tmp'
                torch.save(checkpoint, tmp)
                tmp.replace(out/'student.pt')
                save('selection.json', dict(round=i+1, training_steps=model.num_timesteps, score=score))
        policy = load_actor(out/'student.pt').eval()
        save('measured.json', evaluate(env, policy, 123000, layout, trace=out/'measured_trace.npz'))
        save('heldout.json', [evaluate(env, policy, k) for k in range(89201,89209)])
    finally:
        vec.close()
        env.close()


if __name__ == '__main__':
    main()
