"""Fine-tune a full-opening Student with the deployment dynamics and dense hold rewards."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from .gpu_policy import load_actor
from .open_first_ppo import OpenFirstEnv, PERIOD, init_worker, rollout
from .run_record import write_json


class HoldRewardEnv(OpenFirstEnv):
    def reset(self, **kwargs):
        self.peak_still = 0.
        return super().reset(**kwargs)

    def step(self, action):
        old_height = self.first_height_s
        center = self.data.body(self.box_body).xpos.copy()
        obs, reward, term, trunc, info = super().step(action)
        if self.close_s is not None and not self.ordered:
            reward -= .12
        if self.top_touch or self.table_touch:
            reward -= .12
        if self.first_height_s is None:
            reward -= .04
        elif self.ordered and not (self.top_touch or self.table_touch):
            if old_height is None:
                reward += 2. * max(0., 2. - self.first_height_s)
            if info['bilateral'] and not info['supported'] and info['height_m'] >= self.lift_target:
                displacement = np.linalg.norm(self.data.body(self.box_body).xpos - center)
                reward += .15 * np.exp(-displacement / .00016)
                progress = max(0., self.still_duration - self.peak_still)
                reward += 5. * progress
                self.peak_still = max(self.peak_still, self.still_duration)
        return obs, float(reward), term, trunc, info


class ProgressRewardEnv(OpenFirstEnv):
    """Pay for advances toward the goal once, including one second of stillness."""
    def reset(self, **kwargs):
        self.peak_still = 0.
        return super().reset(**kwargs)

    def step(self, action):
        was_open = self.open_s is not None
        was_closing = self.close_s is not None
        had_grasp = self.first_grasp_s is not None
        had_collision = self.top_touch or self.table_touch
        reached = self.best_lift
        obs, _, term, trunc, info = super().step(action)
        reward = -.025
        if not was_open and self.open_s is not None:
            reward += .4 if self.preopen_drop <= .005 else -.4
        if not was_closing and self.close_s is not None:
            reward += 1.5 if self.ordered else -1.5
        if (self.table_touch or self.top_touch) and not had_collision:
            reward -= 3.
        if self.ordered and not (self.top_touch or self.table_touch):
            if not had_grasp and self.first_grasp_s is not None:
                reward += 1.
            reward += 3. * (self.best_lift - reached) / self.lift_target
            reward += 4. * max(0., self.still_duration - self.peak_still)
            self.peak_still = max(self.peak_still, self.still_duration)
            if self.finish_s is not None:
                reward += 10. + 4. * (3. - self.finish_s)
        if info['lost']:
            reward -= 4.
        return obs, reward, term, trunc, info


def validation_score(rows):
    ordered = [r for r in rows if r['ordered'] and not (r['table'] or r['top_touch'])]
    finished = [r for r in ordered if r['finish_s'] is not None]
    return (sum(r['under2'] for r in finished), len(finished), len(ordered),
            sum(r['clean_hold'] for r in rows), -sum(r['finish_s'] for r in finished))


def main():
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--updates', type=int, default=32)
    parser.add_argument('--seed', type=int, default=48227)
    parser.add_argument('--initial', type=Path, help='Warm start the PPO actor from a training-only search')
    parser.add_argument('--progress-reward', action='store_true')
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--eval-every', type=int, default=4)
    args = parser.parse_args()
    if min(args.updates, args.eval_every, args.lr) <= 0:
        parser.error('updates, eval interval and learning rate must be positive')
    args.out.mkdir(parents=True)
    torch.set_num_threads(1)
    initial = args.initial or args.parent
    parent = load_actor(initial)
    base_config = json.loads((args.parent.parent/'config.json').read_text())
    validation = list(range(654210, 654234))
    heldout = list(range(728400, 728448))
    reward_name = 'ordered_hold_progress' if args.progress_reward else 'ordered_quiet_hold'
    write_json(args.out/'config.json', dict(parent=str(args.parent), validation=validation,
               heldout=heldout, prior_heldout=base_config['heldout'], train_seed=args.seed,
               updates=args.updates, workers=12, period=PERIOD, horizon_s=3.,
               reward=reward_name, bias_radius_m=.010, learning_rate=args.lr, initial=str(initial),eval_every=args.eval_every))
    shutil.copyfile(args.parent.parent/'latest_layout.json', args.out/'latest_layout.json')
    env_type = ProgressRewardEnv if args.progress_reward else HoldRewardEnv
    vec = SubprocVecEnv([env_type]*12, start_method='fork')
    try:
        model = PPO('MlpPolicy', vec, device='cpu', seed=args.seed, learning_rate=args.lr,
                    n_steps=128, batch_size=128, n_epochs=5, gamma=.99,
                    use_sde=True, sde_sample_freq=4, target_kl=.015)
        model.policy.load_state_dict(parent.state_dict())
        with torch.no_grad():
            model.policy.log_std.fill_(-3.65)
        with ProcessPoolExecutor(12, initializer=init_worker) as pool:
            def assess(path, label):
                jobs = [(s, path, None, None, None, None) for s in validation]
                rows = list(pool.map(rollout, jobs))
                write_json(args.out/f'{label}_validation.json', rows)
                score = validation_score(rows)
                print(label, score, flush=True)
                return score
            best = assess(args.parent, 'parent')
            chosen = args.parent
            for n in range(1, args.updates+1):
                model.learn(total_timesteps=12*128, reset_num_timesteps=False)
                if n % args.eval_every and n != args.updates:
                    continue
                path = args.out/f'ppo_{n}.pt'
                torch.save(dict(policy=model.policy.state_dict(), steps=parent.num_timesteps+model.num_timesteps,
                                simulation_profile='SpatialCubeEnv', training_experiment=reward_name),path)
                score = assess(path, path.stem)
                if score > best:
                    chosen, best = path, score
            shutil.copyfile(chosen, args.out/'student.pt')
            write_json(args.out/'selection.json',dict(chosen=str(chosen),score=best,trained_steps=model.num_timesteps))
    finally:
        vec.close()


if __name__ == '__main__':
    main()
