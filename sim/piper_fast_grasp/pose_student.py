"""Evaluate or distill the original-range PPO actor with real FoundationPose RGB-D estimates."""
import argparse
from contextlib import ExitStack, closing
from copy import deepcopy
import json
import logging
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
import torch

from .env import VerticalLift20Env
from .foundation_pose import BoxTracker
from .gpu_policy import load_actor
from .model import SCENES


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def episode(env, seed, policy, tracker, interval, teacher=None, samples=None, *, vision_hz=None):
    truth, _ = env.reset(seed=seed)
    result = dict(seed=seed, layout=env.initial_box_xy_yaw, success=False, steps=0)
    frames = []
    estimate = None
    while not env.done:
        obs = truth.copy()
        if tracker is not None:
            fresh = (env.steps % interval == 0 if vision_hz is None else
                     env.steps * vision_hz // 50 != (env.steps-1) * vision_hz // 50)
            if fresh:
                try:
                    estimate, inference_ms = tracker.estimate(initial=env.steps == 0)
                except ValueError as error:
                    result['perception_failure'] = str(error)
                    break
                dot = abs(float(estimate[3:] @ truth[3:7]))
                frames.append(dict(step=env.steps, inference_ms=inference_ms,
                                   estimate=estimate.tolist(), truth=truth[:7].tolist(),
                                   position_error_mm=float(np.linalg.norm(estimate[:3] - truth[:3]) * 1000),
                                   policy_angle_error_deg=float(np.rad2deg(2*np.arccos(np.clip(dot, 0, 1))))))
            obs[:7] = estimate
        action = policy.predict(obs)[0]
        if samples is not None:
            samples.append((obs, teacher.predict(truth)[0]))
        truth, _, _, _, info = env.step(action)
        result.update(steps=env.steps, success=bool(info['success']), grasp_s=info['first_grasp_s'],
                      liftoff_s=info['first_liftoff_s'], best_lift_m=info['best_lift_m'],
                      elapsed_s=info['elapsed_s'], touched_both=bool(info['touched_both']))
    result['frames'] = frames
    return result


def summarize(rows):
    frames = [frame for row in rows for frame in row['frames']]
    result = dict(successes=sum(row['success'] for row in rows), episodes=len(rows))
    if frames:
        for key in ('position_error_mm', 'policy_angle_error_deg'):
            values = [f[key] for f in frames]
            result[key] = dict(zip(('median', 'p90'), np.percentile(values, [50, 90]).tolist()))
        tracking = [f['inference_ms'] for f in frames if f['step'] > 0]
        result['tracking_median_ms'] = float(np.median(tracking)) if tracking else None
    return result


def fit(student, optimizer, samples, rng):
    observations, actions = (torch.from_numpy(np.stack(col)) for col in zip(*samples))
    actor = student.mlp_extractor.policy_net
    for _ in range(6):
        for batch in torch.randperm(len(samples), generator=rng, device='cpu').split(128):
            # The teacher sends clipped actions to the environment. Penalize excess
            # only when it points away from a saturated target.
            prediction = student.action_net(actor(observations[batch]))
            target = actions[batch]
            residual = prediction - target
            residual = torch.where(target >= 1, residual.clamp_max(0), residual)
            residual = torch.where(target <= -1, residual.clamp_min(0), residual)
            loss = residual.square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--scene', choices=SCENES, default='original')
    p.add_argument('--camera', choices=['grasp_top', 'grasp_detail'])
    p.add_argument('--eval-seed', type=int, default=53001)
    p.add_argument('--episodes', type=int, default=5)
    cadence = p.add_mutually_exclusive_group()
    cadence.add_argument('--vision-interval', type=int, help='50 Hz control steps per RGB-D frame')
    cadence.add_argument('--vision-hz', type=int, choices=range(1,51), metavar='1..50')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--train-rounds', type=int, default=0)
    mode.add_argument('--student', type=Path, help='Evaluate a previously distilled actor alongside the teacher')
    p.add_argument('--episodes-per-round', type=int, default=8)
    p.add_argument('--train-seed', type=int, default=65001)
    args = p.parse_args()
    if args.camera is None:
        args.camera = 'grasp_top' if args.scene in ('d435-right', 'd435-right-cube') else 'grasp_detail'
    if args.vision_interval is None:
        args.vision_interval = 1
        if args.vision_hz is None and args.scene in ('d435-right', 'd435-right-cube'):
            args.vision_hz = 30
    if min(args.episodes, args.vision_interval, args.episodes_per_round) < 1 or args.train_rounds < 0:
        p.error('Provide positive episode counts and frame interval, and nonnegative training rounds')
    eval_seeds = range(args.eval_seed, args.eval_seed + args.episodes)
    train_seeds = range(args.train_seed, args.train_seed + args.episodes_per_round * args.train_rounds)
    if set(eval_seeds).intersection(train_seeds):
        p.error('Use disjoint training and evaluation seeds')
    torch.set_num_threads(1)
    teacher = load_actor(args.teacher).eval()
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/'config.json', {**vars(args), 'teacher': str(args.teacher.resolve()),
               'student': str(args.student.resolve()) if args.student else None,
               'output': str(args.output.resolve()), 'teacher_steps': teacher.num_timesteps,
               'layout_scale': 1, 'image_wh': [640, 480],
               'initial_mask': 'largest_connected_box_component_of_mujoco_segmentation'})
    logging.getLogger().setLevel(logging.WARNING)
    started = perf_counter()
    with ExitStack() as stack:
        env = stack.enter_context(closing(VerticalLift20Env(scene=SCENES[args.scene])))
        renderer = stack.enter_context(closing(mujoco.Renderer(env.model, height=480, width=640)))
        tracker = BoxTracker(env, renderer, args.camera, args.output/'debug')
        summary = {}

        def evaluate(name, actor, sensor):
            rows = []
            for seed in eval_seeds:
                row = episode(env, seed, actor, sensor, args.vision_interval, vision_hz=args.vision_hz)
                rows.append(row)
                write_json(args.output/(name + '.json'), rows)
                print(name, seed, row['success'], row['steps'], flush=True)
            summary[name] = summarize(rows)
            write_json(args.output/'summary.json', summary)

        evaluate('oracle', teacher, None)
        evaluate('foundationpose_frozen', teacher, tracker)
        if args.train_rounds:
            student = deepcopy(teacher)
            params = [*student.mlp_extractor.policy_net.parameters(), *student.action_net.parameters()]
            optimizer = torch.optim.Adam(params, lr=3e-5)
            rng = torch.Generator(device='cpu').manual_seed(args.train_seed)
            samples = []
            seeds = iter(train_seeds)
            for round_id in range(1, args.train_rounds + 1):
                rows = [episode(env, next(seeds), student, tracker, args.vision_interval, teacher, samples,
                                vision_hz=args.vision_hz)
                        for _ in range(args.episodes_per_round)]
                if not samples:
                    raise RuntimeError("No student actions were available for distillation")
                fit(student, optimizer, samples, rng)
                write_json(args.output/f'train_round_{round_id}.json', rows)
                print('DAgger round', round_id, 'aggregated labels', len(samples), flush=True)
            torch.save(dict(policy=student.state_dict(), steps=teacher.num_timesteps,
                            distillation_samples=len(samples)), args.output/'student.pt')
            evaluate('foundationpose_student', student, tracker)
        elif args.student:
            evaluate('foundationpose_student', load_actor(args.student).cpu().eval(), tracker)
    print(json.dumps(summary), f'{perf_counter()-started:.1f} s', flush=True)


if __name__ == '__main__':
    main()
