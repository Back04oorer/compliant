"""Preview a geometry-guided grasp or a saved PPO policy with the seven-axis NERO."""
import argparse
from contextlib import ExitStack, closing, contextmanager
import json
import os
from pathlib import Path
import subprocess
import tempfile

os.environ.setdefault('MUJOCO_GL', 'egl')

import cv2
import mujoco
import numpy as np

from . import is_pose_config
from .env import DT, FastGraspEnv, Lift20Env, VerticalLift20Env
from .model import SCENES


def geometry_actions(env, open_jaws, *, descend_s=.4, close_s=1., raise_s=1.45,
                     closed_width=-.55, raise_height=.095):
    start = env.data.body('box').xpos.copy()
    box_x = env.data.body('box').xmat.reshape(3, 3)[:, 0]
    yaw = np.arctan2(box_x[1], box_x[0])
    for step in range(200):
        t = step*DT
        ref = env.reference.site_xpos[env.tip]
        wrist_x = -env.reference.site_xmat[env.tip].reshape(3, 3)[:, 0]
        wrist_yaw = np.arctan2(wrist_x[1], wrist_x[0])
        target = start.copy()
        target[2] += .075 if t < descend_s else raise_height if t >= raise_s else 0.
        move = np.clip((target-ref)*.4/.008, -1., 1.)
        width = 1. if open_jaws or t < close_s else closed_width
        yield np.r_[move, np.clip((yaw-wrist_yaw)*.4/.035, -1., 1.), width]


@contextmanager
def video_output(env, path):
    if path is None:
        yield None, None
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=path.parent))) / 'preview.mp4'
        detail = stack.enter_context(closing(mujoco.Renderer(env.model, height=360, width=480)))
        encoder = stack.enter_context(subprocess.Popen([
            'ffmpeg', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '480x360',
            '-r', '25', '-i', '-', '-an', '-c:v', 'libx264', '-threads', '2', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(tmp)], stdin=subprocess.PIPE))
        yield encoder.stdin, detail
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Could not encode the grasp preview')
        tmp.replace(path)


def rollout(env, seed, *, open_jaws=False, writer=None, detail=None, policy=None, recorded=None, timing=None):
    options = None if recorded is None else {'box_xy_yaw': recorded['box_xy_yaw']}
    obs, _ = env.reset(seed=seed, options=options)
    if recorded is None:
        actions = geometry_actions(env, open_jaws, **(timing or {}))
        label = 'PPO' if policy is not None else 'Script'
    else:
        recorded_actions = recorded['actions']
        if not 1 <= len(recorded_actions) <= 200:
            raise ValueError('A recorded grasp must contain 1 to 200 actions')
        actions = iter(recorded_actions)
        label = 'PPO training'
    peak, total = 0., 0.
    for step in range(200):
        if recorded is not None and step >= len(recorded_actions):
            raise ValueError('Recorded actions ended before the episode finished')
        action = next(actions) if policy is None else policy.predict(obs, deterministic=True)[0]
        obs, reward, terminated, truncated, info = env.step(action)
        peak, total = max(peak, info['peak_load_n']), total+reward
        if writer is not None and step % 2 == 0:
            detail.update_scene(env.data, camera='grasp_detail')
            detail.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            image = cv2.cvtColor(detail.render(), cv2.COLOR_RGB2BGR)
            top = cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR)
            image[:120, :160] = top
            status = f"{label}  {(step+1)*DT:.2f}s   lift {info['height_m']*100:.1f} cm   hold {info['hold_s']:.2f}s"
            cv2.putText(image, status, (12, image.shape[0]-14),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(image.tobytes())
        if terminated or truncated:
            if recorded is not None and step + 1 != len(recorded_actions):
                raise ValueError('Replay ended at a different step from the recorded episode')
            return dict(seed=seed, success=info['success'], time_s=(step+1)*DT,
                        height_m=info['height_m'], hold_s=info['hold_s'],
                        best_lift_m=info['best_lift_m'], best_alignment_m=info['best_alignment_m'],
                        touched_both=info['touched_both'], lost=info['lost'],
                        peak_simulated_load_n=round(peak, 2), reward=round(total, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--scene', choices=SCENES, help='Defaults to the checkpoint scene or original')
    parser.add_argument('--video', type=Path, help='MP4 of the first episode')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--open-jaws', action='store_true', help='Negative control')
    group.add_argument('--policy', type=Path, help='Run a saved PPO checkpoint with deterministic actions')
    group.add_argument('--lift20-timing', type=Path, help='Replay a Lift20 CEM timing policy JSON')
    group.add_argument('--recorded', type=Path, help='Replay the exact actions in a saved rollout NPZ')
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    if args.recorded and args.episodes != 1:
        parser.error('A saved rollout contains one episode')
    with ExitStack() as stack:
        timing = json.loads(args.lift20_timing.read_text()) if args.lift20_timing else None
        recorded = stack.enter_context(np.load(args.recorded, allow_pickle=False)) if args.recorded else None
        cfg = {}
        if args.policy:
            config_path = args.policy.parent / 'config.json'
            cfg = json.loads(config_path.read_text()) if config_path.is_file() else {}
        elif recorded is not None:
            cfg = {k: recorded[k].item() for k in ('robot', 'observation', 'task', 'contact_region', 'reward', 'scene') if k in recorded}
        if (args.policy or recorded is not None) and not is_pose_config(cfg):
            parser.error('Select a NERO Pose PPO checkpoint with its config.json or a matching rollout')
        lift20 = args.lift20_timing or cfg.get('task') == 'lift20'
        env_type = Lift20Env if lift20 else FastGraspEnv
        if cfg.get('reward') == VerticalLift20Env.reward_name:
            env_type = VerticalLift20Env
        scene = SCENES[args.scene or cfg.get('scene', 'original')]
        env = stack.enter_context(closing(env_type(scene=scene)))
        if cfg and lift20:
            env.require_inner_contact = cfg.get('contact_region') == 'inner_pad'
            env.liftoff_reward = cfg.get('reward') in (Lift20Env.reward_name, VerticalLift20Env.reward_name)
        policy = None
        if args.policy:
            if args.policy.suffix == '.pt':
                from .gpu_policy import load_actor
                policy = load_actor(args.policy).eval()
            else:
                from stable_baselines3 import PPO
                policy = PPO.load(args.policy, env=env)

        for i in range(args.episodes):
            video = args.video if i == 0 else None
            with video_output(env, video) as (writer, detail):
                result = rollout(env, args.seed+i, open_jaws=args.open_jaws, writer=writer,
                                 detail=detail, policy=policy, recorded=recorded, timing=timing)
            print(json.dumps(result), flush=True)
            if video:
                print(args.video.resolve(), flush=True)


if __name__ == '__main__':
    main()
