"""Fixed-home PPO trial for two-finger alignment; saves physical outcomes by episode."""
import argparse
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from functools import partial
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from . import POSE_CONFIG, is_pose_config
from .best_rollouts import BestRollouts
from .env import FastGraspEnv, Lift20Env, ROOT
from .live import LiveProgress
from .run_record import record_run, write_json, write_status


def train_env(num_envs, output, live=False, env_type=FastGraspEnv):
    factories = [partial(env_type, start='home') for _ in range(num_envs)]
    if live:
        from .live import LiveCamera
        factories[0] = partial(LiveCamera, output, env_type)
    vec = DummyVecEnv(factories) if num_envs == 1 else SubprocVecEnv(
        factories, start_method='fork' if env_type is Lift20Env else 'forkserver')
    fields = ('success', 'lost', 'touched_both', 'best_lift_m', 'best_alignment_m')
    if env_type is Lift20Env:
        fields += ('first_grasp_s', 'first_liftoff_s')
    return VecMonitor(vec, str(output/'monitor.csv'), info_keywords=fields)


def evaluate(policy, env, seeds, deterministic, heartbeat=None):
    rows = []
    for seed in seeds:
        if heartbeat:
            heartbeat()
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
    p.add_argument('--steps', type=int, default=16384, help='Training samples, in whole rollouts')
    p.add_argument('--seed', type=int, default=3)
    p.add_argument('--envs', type=int, default=1, choices=(1, 4, 8, 16))
    p.add_argument('--task', choices=('grasp5', 'lift20'), default='grasp5')
    p.add_argument('--resume', type=Path, help='Continue a fixed-home B PPO checkpoint')
    p.add_argument('--benchmark', action='store_true', help='Warm up for one rollout, then time learning only')
    p.add_argument('--rollout-save-steps', type=int, default=1_024_000,
                   help='Save the four best completed training episodes per interval (0 disables)')
    p.add_argument('--eval-episodes', type=int, help='Fixed evaluation layouts (lift20: 32, grasp5: 12)')
    p.add_argument('--live', action='store_true', help='Publish worker 0 camera, progress and periodic weights locally')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.eval_episodes is None:
        args.eval_episodes = 32 if args.task == 'lift20' else 12
    env_type = Lift20Env if args.task == 'lift20' else FastGraspEnv
    rollout_size = 128 * args.envs if args.task == 'lift20' else 512
    if args.steps < rollout_size or args.steps % rollout_size or args.eval_episodes < 1:
        p.error(f'Use a positive multiple of {rollout_size} steps and at least one evaluation episode')
    if args.rollout_save_steps < 0 or args.rollout_save_steps % args.envs:
        p.error('--rollout-save-steps must be zero or a positive multiple of --envs')
    if args.resume:
        source_cfg = args.resume.parent/'config.json'
        if not source_cfg.is_file() or not is_pose_config(json.loads(source_cfg.read_text())):
            p.error('Resume requires a NERO Pose PPO checkpoint and its config.json')
        if json.loads(source_cfg.read_text()).get('task', 'grasp5') != args.task:
            p.error('Checkpoint belongs to a different lift task')
        zip_path = Path(f'{args.resume}.zip')
        if not args.resume.is_file() and zip_path.is_file():
            args.resume = zip_path
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = args.output or ROOT/'outputs/nero_fast_grasp'/f'ppo_pose_{stamp}'
    output.mkdir(parents=True, exist_ok=False)
    seeds = range(10000, 10000+args.eval_episodes) if not args.benchmark else ()
    config = dict(**POSE_CONFIG, seed=args.seed, steps=args.steps, start='home', task=args.task, lift_target_m=env_type.lift_target,
                  reward=Lift20Env.reward_name if args.task == 'lift20' else 'opposing_faces_3mm',
                  eval_seeds=list(seeds), n_envs=args.envs, n_steps=rollout_size//args.envs,
                  batch_size=64, n_epochs=4, gamma=.995, benchmark=args.benchmark, live=args.live,
                  rollout_size=rollout_size,
                  rollout_save_steps=0 if args.benchmark else args.rollout_save_steps,
                  resume=str(args.resume.resolve()) if args.resume else None)
    config['contact_region'] = 'inner_pad' if env_type.require_inner_contact else 'whole_finger'
    if args.task == 'lift20':
        config.update(liftoff_clearance_m=env_type.liftoff_m, contact_bonus=env_type.contact_bonus,
                      liftoff_bonus=env_type.liftoff_bonus, time_cost_per_s=.25)
    print(output, flush=True)
    with ExitStack() as stack:
        stack.enter_context(record_run(output, config, args.resume))
        torch.set_num_threads(2)
        train = stack.enter_context(closing(train_env(args.envs, output, live=args.live, env_type=env_type)))
        params = {k: config[k] for k in ('seed', 'n_steps', 'batch_size', 'n_epochs', 'gamma')}
        if args.resume:
            policy = PPO.load(args.resume, env=train, device='auto', **params)
        else:
            exploration = dict(use_sde=True, sde_sample_freq=8, policy_kwargs=dict(log_std_init=-1.5)) if args.task == 'lift20' else {}
            policy = PPO('MlpPolicy', train, device='cpu' if exploration else 'auto',
                         verbose=int(args.live), **exploration, **params)
        assert policy.rollout_buffer.buffer_size * policy.rollout_buffer.n_envs == rollout_size
        config.update(initial_timesteps=policy.num_timesteps, device=str(policy.device), use_sde=policy.use_sde,
                      sde_sample_freq=policy.sde_sample_freq)
        write_json(output/'config.json', config)
        callbacks = [LiveProgress(output, save_checkpoints=args.live)]
        if args.live and not args.benchmark:
            watcher = stack.enter_context(subprocess.Popen([
                sys.executable, '-m', 'sim.piper_fast_grasp.checkpoint_eval', str(output)]))
            stack.callback(watcher.terminate)
        if args.benchmark:
            warmup = LiveProgress(output, 'warmup', save_checkpoints=args.live)
            policy.learn(rollout_size, reset_num_timesteps=False, callback=warmup)
        else:
            test = stack.enter_context(closing(env_type(start='home')))
            if args.rollout_save_steps:
                callbacks.append(BestRollouts(output, args.rollout_save_steps, test))
        for stage in ('before', 'after'):
            if stage == 'after':
                if policy.device.type == 'cuda':
                    torch.cuda.synchronize(policy.device)
                start = perf_counter()
                policy.learn(args.steps, reset_num_timesteps=False, callback=callbacks, log_interval=8)
                if policy.device.type == 'cuda':
                    torch.cuda.synchronize(policy.device)
                elapsed = perf_counter() - start
                timing = dict(seconds=elapsed, steps_per_second=args.steps/elapsed,
                              warmup_steps=rollout_size if args.benchmark else 0, final_timesteps=policy.num_timesteps)
                (output/'timing.json').write_text(json.dumps(timing, indent=2)+'\n')
                print(f'{args.envs} env(s): {args.steps/elapsed:.1f} training steps/s', flush=True)
                if args.benchmark:
                    write_status(output, 'complete', policy.num_timesteps)
                    return
                policy.save(output/'policy')
            if args.benchmark:
                continue
            # Fixed evaluation layouts and action noise, independent of training RNG.
            with torch.random.fork_rng(devices=[policy.device] if policy.device.type == 'cuda' else []):
                torch.manual_seed(71903)
                for mode in ('deterministic', 'sampled'):
                    heartbeat = partial(write_status, output, 'initial_eval' if stage == 'before' else 'final_eval',
                                        policy.num_timesteps)
                    rows = evaluate(policy, test, seeds, deterministic=mode == 'deterministic', heartbeat=heartbeat)
                    (output/f'{stage}_{mode}.json').write_text(json.dumps(rows, indent=2)+'\n')
                    successes = sum(r['success'] for r in rows)
                    touches = sum(r['touched_both'] for r in rows)
                    lift = 1000*np.mean([r['best_lift_m'] for r in rows])
                    print(f'{stage} {mode}: {successes}/{len(rows)} held, {touches} bilateral, '
                          f'mean best supported-by-jaws lift {lift:.1f} mm', flush=True)
        write_status(output, 'complete', policy.num_timesteps)


if __name__ == '__main__':
    main()
