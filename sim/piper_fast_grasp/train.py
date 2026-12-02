"""Fixed-home PPO trial for two-finger alignment; saves physical outcomes by episode."""
import argparse
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from functools import partial
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from .best_rollouts import BestRollouts
from .env import FastGraspEnv, ROOT


def train_env(num_envs, output, critic_pose=False, live=False):
    factories = [partial(FastGraspEnv, start='home', critic_pose=critic_pose) for _ in range(num_envs)]
    if live:
        from .live import LiveCamera
        factories[0] = partial(LiveCamera, output, critic_pose)
    vec = DummyVecEnv(factories) if num_envs == 1 else SubprocVecEnv(factories, start_method='forkserver')
    return VecMonitor(vec, str(output/'monitor.csv'), info_keywords=(
        'success', 'lost', 'touched_both', 'best_lift_m', 'best_alignment_m'))


def evaluate(policy, env, seeds, deterministic):
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        total, peak = 0., 0.
        for step in range(1, 201):
            action, _ = policy.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            peak = max(peak, info['peak_load_n'])
            if terminated or truncated:
                rows.append(dict(seed=seed, steps=step, timeout=truncated, reward=total,
                                 peak_load_n=peak, **{key: info[key] for key in
                                 ('success', 'lost', 'touched_both', 'best_alignment_m', 'best_lift_m')}))
                break
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps', type=int, default=16384, help='Multiple of the 512-step rollout')
    p.add_argument('--seed', type=int, default=3)
    p.add_argument('--envs', type=int, default=1, choices=(1, 4, 8))
    p.add_argument('--resume', type=Path, help='Continue a fixed-home B PPO checkpoint')
    p.add_argument('--dino-weights', type=Path, help='Local pretrained DINOv3 ViT/16 directory; enables the asymmetric critic')
    p.add_argument('--benchmark', action='store_true', help='Warm up for 512 steps, then time learning only')
    p.add_argument('--rollout-save-steps', type=int, default=1_024_000,
                   help='Save the four best completed training episodes per interval (0 disables)')
    p.add_argument('--eval-episodes', type=int, default=12)
    p.add_argument('--live', action='store_true', help='Publish worker 0 camera, progress and periodic weights locally')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.steps < 512 or args.steps % 512 or args.eval_episodes < 1:
        p.error('Use a positive multiple of 512 training steps and at least one evaluation episode')
    if args.rollout_save_steps < 0 or args.rollout_save_steps % args.envs:
        p.error('--rollout-save-steps must be zero or a positive multiple of --envs')
    weights = args.dino_weights.resolve() if args.dino_weights else None
    if args.resume:
        source_cfg = args.resume.parent/'config.json'
        previous = json.loads(source_cfg.read_text()).get('dino_weights') if source_cfg.exists() else None
        saved = (ROOT/previous).resolve() if previous else None
        if weights and weights != saved:
            p.error('Resume with the same encoder as the checkpoint, or start a new run')
        weights = saved
    if weights and not (weights/'model.safetensors').is_file():
        p.error(f'Missing pretrained model.safetensors in {weights}')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = args.output or ROOT/'outputs/fast_grasp'/f'ppo_B_home_{stamp}'
    output.mkdir(parents=True, exist_ok=False)
    seeds = range(10000, 10000+args.eval_episodes) if not args.benchmark else ()
    config = dict(seed=args.seed, steps=args.steps, start='home', reward='opposing_faces_3mm',
                  eval_seeds=list(seeds), n_envs=args.envs, n_steps=512//args.envs,
                  batch_size=64, n_epochs=4, gamma=.995, benchmark=args.benchmark,
                  dino_weights=str(weights.relative_to(ROOT) if weights.is_relative_to(ROOT) else weights) if weights else None,
                  rollout_save_steps=0 if args.benchmark else args.rollout_save_steps,
                  resume=str(args.resume.resolve()) if args.resume else None)
    print(output, flush=True)
    torch.set_num_threads(2)
    with ExitStack() as stack:
        train = stack.enter_context(closing(train_env(args.envs, output, critic_pose=bool(weights), live=args.live)))
        policy_type = 'MultiInputPolicy'
        if weights:
            from .drift import DriftPolicy, FrozenPatches, PatchObservations, RGBActor
            encoder = FrozenPatches(weights, 'cuda' if torch.cuda.is_available() else 'cpu')
            train = PatchObservations(train, encoder)
            policy_type = DriftPolicy
        params = {k: config[k] for k in ('seed', 'n_steps', 'batch_size', 'n_epochs', 'gamma')}
        if args.resume:
            policy = PPO.load(args.resume, env=train, device='auto', **params)
        else:
            policy = PPO(policy_type, train, device='auto', **params)
        actor = RGBActor(policy, encoder) if weights else policy
        assert policy.rollout_buffer.buffer_size * policy.rollout_buffer.n_envs == 512
        config.update(initial_timesteps=policy.num_timesteps, device=str(policy.device))
        (output/'config.json').write_text(json.dumps(config, indent=2)+'\n')
        callbacks = []
        if args.live:
            from .live import LiveProgress, write_status
            callbacks.append(LiveProgress(output))
            write_status(output, 'initial_eval', policy.num_timesteps)
        if args.benchmark:
            policy.learn(512, reset_num_timesteps=False)
        else:
            test = stack.enter_context(closing(FastGraspEnv(start='home')))
            if args.rollout_save_steps:
                callbacks.append(BestRollouts(output, args.rollout_save_steps, test))
        for stage in ('before', 'after'):
            if stage == 'after':
                if policy.device.type == 'cuda':
                    torch.cuda.synchronize(policy.device)
                start = perf_counter()
                policy.learn(args.steps, reset_num_timesteps=False, callback=callbacks)
                if policy.device.type == 'cuda':
                    torch.cuda.synchronize(policy.device)
                elapsed = perf_counter() - start
                timing = dict(seconds=elapsed, steps_per_second=args.steps/elapsed,
                              warmup_steps=512 if args.benchmark else 0, final_timesteps=policy.num_timesteps)
                (output/'timing.json').write_text(json.dumps(timing, indent=2)+'\n')
                print(f'{args.envs} env(s): {args.steps/elapsed:.1f} training steps/s', flush=True)
                if args.benchmark:
                    return
                policy.save(output/'policy')
                if args.live:
                    write_status(output, 'final_eval', policy.num_timesteps)
            if args.benchmark:
                continue
            # Fixed evaluation layouts and action noise, independent of training RNG.
            with torch.random.fork_rng(devices=[policy.device] if policy.device.type == 'cuda' else []):
                torch.manual_seed(71903)
                for mode in ('deterministic', 'sampled'):
                    rows = evaluate(actor, test, seeds, deterministic=mode == 'deterministic')
                    (output/f'{stage}_{mode}.json').write_text(json.dumps(rows, indent=2)+'\n')
                    successes = sum(r['success'] for r in rows)
                    touches = sum(r['touched_both'] for r in rows)
                    lift = 1000*np.mean([r['best_lift_m'] for r in rows])
                    print(f'{stage} {mode}: {successes}/{len(rows)} held, {touches} bilateral, '
                          f'mean best supported-by-jaws lift {lift:.1f} mm', flush=True)
        if args.live:
            write_status(output, 'complete', policy.num_timesteps)


if __name__ == '__main__':
    main()
