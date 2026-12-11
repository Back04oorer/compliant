"""Run fresh episodes at real time using the latest saved PPO policy."""
import argparse
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
from time import monotonic, sleep

os.environ.setdefault('MUJOCO_GL', 'egl')

import mujoco
import torch
from stable_baselines3 import PPO

from .env import DT, Lift20Env
from .live import publish_jpeg
from .model import SCENES


def preview(run):
    config = json.loads((run/'config.json').read_text())
    if config.get('task') != 'lift20':
        raise ValueError('Expected a Lift20 training directory')
    torch.set_num_threads(1)
    gpu = config.get('physics') == 'mujoco_warp'
    extension = '.pt' if gpu else '.zip'
    stamp = None
    policy = None
    with ExitStack() as stack:
        env = stack.enter_context(closing(Lift20Env(scene=SCENES[config.get('scene','original')])))
        if config.get('frozen_tracker'):
            from .tracking_domain import attach_tracker
            attach_tracker(env, Path(config['frozen_tracker']))
        detail = stack.enter_context(closing(mujoco.Renderer(env.model, height=360, width=480)))
        for episode in range(1_000_000):
            final = (run/('policy'+extension)).is_file()
            checkpoint = run/(('policy' if final else 'latest')+extension)
            if not checkpoint.exists():
                sleep(1)
                continue
            current = (checkpoint.name, checkpoint.stat().st_mtime_ns)
            if current != stamp:
                if gpu:
                    from .gpu_policy import load_actor
                    policy = load_actor(checkpoint)
                else:
                    policy = PPO.load(checkpoint, device='cpu')
                stamp = current
            obs, _ = env.reset(seed=40000+episode, options={"layout_scale": config.get("layout_scale", 1.)})
            deadline = monotonic()
            for step in range(200):
                action, _ = policy.predict(obs, deterministic=True)
                obs, _, done, truncated, _ = env.step(action)
                if step % 2 == 0:
                    detail.update_scene(env.data, camera='grasp_detail')
                    detail.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                    publish_jpeg(run, 'policy_side', detail.render())
                    publish_jpeg(run, 'policy_top', env.render())
                    if step == 0:
                        tmp = run/'preview.tmp'
                        tmp.write_text(json.dumps(dict(steps=policy.num_timesteps)))
                        tmp.replace(run/'preview.json')
                deadline = max(deadline+DT, monotonic())
                sleep(max(0, deadline-monotonic()))
                if done or truncated:
                    break
            if final and not gpu:
                return


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    preview(parser.parse_args().run)
