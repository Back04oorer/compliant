"""Keep the best complete PPO training episodes in each environment-step interval."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from . import POSE_CONFIG
from .demo import rollout, video_output


def grasp_rank(episode):
    return (episode['success'], -episode['steps'] if episode['success'] else 0,
            episode['best_lift_m'], episode['touched_both'], -episode['best_alignment_m'],
            episode['reward'])


class BestRollouts(BaseCallback):
    def __init__(self, output, interval, replay_env):
        super().__init__()
        self.root = output/'best_rollouts'
        self.interval = interval
        self.replay_env = replay_env

    def _on_training_start(self):
        self.start_step = self.num_timesteps
        self.actions = [[] for _ in range(self.training_env.num_envs)]
        self.best = []
        self.completed = 0

    def _on_step(self):
        for worker, action in enumerate(self.locals['clipped_actions']):
            actions = self.actions[worker]
            actions.append(action.copy())
            if not self.locals['dones'][worker]:
                continue
            info = self.locals['infos'][worker]
            episode = {key: info[key] for key in
                       ('success', 'lost', 'touched_both', 'best_lift_m', 'best_alignment_m')}
            episode.update(steps=len(actions), reward=float(info['episode']['r']), worker=worker,
                           end_step=self.num_timesteps, box_xy_yaw=info['initial_box_xy_yaw'])
            self.best.append((episode, actions))
            self.best.sort(key=lambda item: grasp_rank(item[0]), reverse=True)
            del self.best[4:]
            self.completed += 1
            self.actions[worker] = []
        if self.num_timesteps - self.start_step == self.interval:
            self._save_window()
        return True

    def _on_training_end(self):
        if self.num_timesteps > self.start_step:
            self._save_window()

    def _save_window(self):
        if self.best:
            self.root.mkdir(parents=True, exist_ok=True)
            target = self.root/f'steps_{self.start_step:09d}_{self.num_timesteps:09d}'
            rows = []
            with TemporaryDirectory(dir=self.root) as temp:
                batch = Path(temp)/'rollouts'
                batch.mkdir()
                for rank, (episode, actions) in enumerate(self.best, 1):
                    stem = f'rank_{rank:02d}'
                    np.savez_compressed(batch/f'{stem}.npz', **POSE_CONFIG, contact_region='inner_pad' if self.replay_env.require_inner_contact else 'whole_finger',
                                        reward=self.replay_env.reward_name if self.replay_env.liftoff_reward else 'legacy',
                                        task='lift20' if self.replay_env.lift_target == .20 else 'grasp5',
                                        box_xy_yaw=episode['box_xy_yaw'], actions=actions)
                    rows.append(dict(**episode, rank=rank, recording=f'{stem}.npz'))
                index = dict(start_step=self.start_step, end_step=self.num_timesteps,
                             complete_episodes=self.completed, rollouts=rows)
                (batch/'index.json').write_text(json.dumps(index, indent=2)+'\n')
                batch.rename(target)
            # Commit the original actions first, so encoder failures cannot lose them.
            for row in rows:
                path = target/row['recording']
                try:
                    with np.load(path, allow_pickle=False) as data, video_output(
                            self.replay_env, path.with_suffix('.mp4')) as (writer, detail):
                        actual = rollout(self.replay_env, None, recorded=data, writer=writer, detail=detail)
                        if (any(actual[k] != row[k] for k in ('success', 'touched_both', 'lost'))
                                or any(not np.isclose(actual[k], row[k], atol=1e-8)
                                       for k in ('best_lift_m', 'best_alignment_m'))
                                or not np.isclose(actual['reward'], row['reward'], atol=.001)):
                            raise ValueError('Replay outcomes differ from the training episode')
                except (OSError, RuntimeError, ValueError) as exc:
                    print(f'Could not render {path}: {exc}', flush=True)
            print(f'Saved {len(rows)} of {self.completed} training episodes to {target}', flush=True)
        self.start_step = self.num_timesteps
        self.best = []
        self.completed = 0
