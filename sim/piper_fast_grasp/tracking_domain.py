"""Measure the original Lift20 workspace and evaluate a replacement arm controller."""
import argparse
import itertools
import json
from pathlib import Path
import mujoco
import numpy as np
import torch

from .env import HOME, VerticalLift20Env
from .gpu_policy import load_actor
from .run_record import write_json


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def yaw(rot):
    return np.arctan2(rot[1, 0], rot[0, 0])


def attach_tracker(env, path):
    from .tracking_policy import ARM_STEP, Policy
    checkpoint = torch.load(path, map_location='cpu')
    reference_features = bool(checkpoint['config'].get('forward_prior'))
    tracking = Policy(reference_features)
    tracking.load_state_dict(checkpoint['policy'])
    tracking.eval()

    target = np.empty(3)
    heading = 0.0

    def command(a):
        nonlocal heading
        ref = env.reference
        actual_rot = env.data.site_xmat[env.tip].reshape(3, 3)
        if reference_features:
            mujoco.mj_kinematics(env.model, ref)
            ref_rot = ref.site_xmat[env.tip].reshape(3, 3)
            target[:] = ref.site_xpos[env.tip]
            heading = yaw(ref_rot)
        elif env.steps == 0:
            target[:] = env.data.site_xpos[env.tip]
            heading = yaw(actual_rot)
        target[:] += .008*a[:3]
        heading += .035*a[3]
        dp = target - env.data.site_xpos[env.tip]
        dyaw = heading - yaw(actual_rot)
        q = env.data.qpos[env.qa]
        obs = np.r_[q - HOME, .2*env.data.qvel[env.dofs], 10*(ref.qpos[env.qa]-q),
                    dp/.03, np.sin(dyaw), np.cos(dyaw), actual_rot[:2, 2], a[:4]]
        if reference_features:
            tilt = np.cross(ref_rot[:, 2], [0, 0, -1])
            obs = np.r_[obs, ref.qpos[env.qa], .008*a[:3], .3*tilt[:2], .035*a[3]]
        with torch.no_grad():
            delta = tracking.actor(torch.from_numpy(obs.astype(np.float32))).clamp(-1, 1).numpy()
        ref.qpos[env.qa] = np.clip(ref.qpos[env.qa] + ARM_STEP*delta, *env.limits)
        return .025*(a[4]+1)
    env._command = command


def measure(run, output, tracker=None, heldout=False):
    torch.set_num_threads(1)
    policy = load_actor(run/'policy.pt').eval()
    cfg = json.loads((run/'config.json').read_text())
    scale = cfg['layout_scale']
    if heldout:
        layouts = [row['layout'] for row in json.loads((run/'after_deterministic.json').read_text())]
    else:
        # Include the faces/edges of the configured reset distribution.
        bounds = np.array([.025, .045, np.pi/4])*scale
        offsets = list(itertools.product((-1, 0, 1), (-1, 0, 1), (-1, -.5, 0, .5, 1)))
        offsets.extend(np.random.default_rng(8123).uniform(-1, 1, (128, 3)))
        layouts = np.array(offsets)*bounds + [.38, 0, 0]
    env = VerticalLift20Env()
    if tracker:
        attach_tracker(env, tracker)
    poses, joints, commands, cases = [], [], [], []
    successful_bounds, paths = [], []
    for i, layout in enumerate(layouts):
        offset = len(poses)
        obs, _ = env.reset(seed=i, options={'box_xy_yaw':layout})
        while True:
            rot = env.data.site_xmat[env.tip].reshape(3, 3)
            poses.append(np.r_[env.data.site_xpos[env.tip], wrap(yaw(rot)-np.pi)])
            joints.append(env.data.qpos[env.qa].copy())
            action, _ = policy.predict(obs)
            commands.append(action[:4])
            obs, _, term, trunc, info = env.step(action)
            if term or trunc:
                rot = env.data.site_xmat[env.tip].reshape(3, 3)
                poses.append(np.r_[env.data.site_xpos[env.tip], wrap(yaw(rot)-np.pi)])
                joints.append(env.data.qpos[env.qa].copy())
                if heldout and tracker is None:
                    paths.append(np.asarray(poses[offset:], dtype=np.float32))
                if info['success']:
                    successful_bounds.extend((np.min(poses[offset:], axis=0), np.max(poses[offset:], axis=0)))
                cases.append(dict(layout=list(layout), steps=env.steps, success=bool(info['success'])))
                break
    env.close()
    def limits(values):
        return [np.min(values, axis=0).tolist(), np.max(values, axis=0).tolist()]
    result = dict(source=str(run), controller=str(tracker or 'IK'), layouts=len(cases),
                  success=sum(r['success'] for r in cases), tcp_xyz_yaw_from_home=limits(poses),
                  joints=limits(joints), normalized_command=limits(commands), cases=cases)
    if successful_bounds:
        result['successful_tcp_xyz_yaw_from_home'] = limits(successful_bounds)
    if paths:
        np.savez_compressed(output.with_suffix('.npz'), pose=np.concatenate(paths),
                            lengths=np.array([len(path) for path in paths]))
    if not heldout and tracker is None:
        # Unordered reset poses only. Discard transitions, actions and episode ordering.
        poses_array = np.asarray(poses)
        cells = np.floor(poses_array / [.01, .01, .01, .10]).astype(int)
        shuffled = np.random.default_rng(487).permutation(len(cells))
        _, index = np.unique(cells[shuffled], axis=0, return_index=True)
        indices = shuffled[index]
        np.savez_compressed(output.with_suffix('.npz'), q=np.asarray(joints)[indices].astype('f'),
                            pose=poses_array[indices].astype('f'))
        result['occupied_reset_cells'] = len(indices)
    write_json(output, result)
    print({k:v for k,v in result.items() if k!='cases'}, flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--tracker', type=Path)
    p.add_argument('--heldout', action='store_true')
    a=p.parse_args()
    measure(a.run, a.output, a.tracker, a.heldout)
