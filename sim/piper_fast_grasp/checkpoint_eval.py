"""Evaluate live PPO checkpoints on the run's fixed evaluation layouts."""
import argparse
from contextlib import closing
import json
from pathlib import Path
from time import sleep, time

import torch
from stable_baselines3 import PPO

from .env import FastGraspEnv, Lift20Env
from .monitor import read_json
from .train import evaluate


def watch(run):
    config = json.loads((run / 'config.json').read_text())
    env_type = Lift20Env if config.get('task') == 'lift20' else FastGraspEnv
    checkpoint = run / 'latest.zip'
    last_stamp = None
    torch.set_num_threads(1)
    with closing(env_type(start='home')) as env:
        if isinstance(env, Lift20Env):
            env.require_inner_contact = config.get('contact_region') == 'inner_pad'
            env.liftoff_reward = config.get('reward') == env.reward_name
        while True:
            state = read_json(run / 'progress.json', {})
            if state.get('phase') in ('final_eval', 'complete', 'interrupted', 'failed'):
                return
            if state.get('updated') and time() - state['updated'] > 180:
                return
            if checkpoint.exists():
                stamp = checkpoint.stat().st_mtime_ns
                if stamp != last_stamp:
                    model = PPO.load(checkpoint, device='cpu')
                    rows = evaluate(model, env, config['eval_seeds'], deterministic=True)
                    result = dict(steps=model.num_timesteps, episodes=rows)
                    tmp = run / 'checkpoint_eval.tmp'
                    tmp.write_text(json.dumps(result)+'\n')
                    tmp.replace(run / 'checkpoint_eval.json')
                    last_stamp = stamp
            sleep(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    watch(parser.parse_args().run)
