"""Paired, deterministic evaluation in the original 1 kHz MuJoCo scene."""
import argparse
import json
from pathlib import Path

import torch
from .env import VerticalLift20Env
from .gpu_policy import load_actor
from .model import SCENE, SCENES


def evaluate(checkpoint, layouts, output, scene=SCENE, tracker=None):
    torch.set_num_threads(1)
    if checkpoint.suffix == ".zip":
        from stable_baselines3 import PPO
        policy = PPO.load(checkpoint, device="cpu")
    else:
        policy = load_actor(checkpoint)
    env = VerticalLift20Env(scene=scene)
    if tracker:
        from .tracking_domain import attach_tracker
        attach_tracker(env, tracker)
    rows = []
    for layout in layouts:
        seed = layout['seed']
        options = {'box_xy_yaw': layout['box_xy_yaw']} if 'box_xy_yaw' in layout else None
        obs, _ = env.reset(seed=seed, options=options)
        for step in range(1, 201):
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            if term or trunc:
                break
        xy = env.data.geom_xpos[env.box, :2]
        out_xy = bool((xy <= env.xy_min).any() or (xy >= env.xy_max).any())
        row = dict(seed=seed, layout=env.initial_box_xy_yaw, steps=step,
                   held_xy_exit=bool(out_xy and info['bilateral'] and not info['supported']),
                   max_drift_m=env.max_airborne_drift if env.first_liftoff_s is not None else None,
                   **{k:info[k] for k in ('success','lost','first_grasp_s','first_liftoff_s','best_lift_m')})
        if checkpoint.suffix == ".zip":
            assert (row['steps'],row['success'],row['lost']) == (layout['steps'],layout['success'],layout['lost'])
        rows.append(row)
    env.close()
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows, indent=2)+'\n')
    tmp.replace(output)
    print(output, sum(x['success'] for x in rows), '/', len(rows), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('checkpoint','layouts','output'):
        p.add_argument(arg,type=Path)
    p.add_argument('--scene',choices=SCENES,default='original')
    p.add_argument('--tracker',type=Path)
    args = p.parse_args()
    evaluate(args.checkpoint,json.loads(args.layouts.read_text()),args.output,SCENES[args.scene],args.tracker)
