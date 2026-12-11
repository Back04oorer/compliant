"""Headless wall-time benchmark for fast acquisition and a 20 cm lift."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np

from .demo import geometry_actions
from .env import Lift20Env

# Seconds before descent, descent-to-close delay, close-to-raise delay, jaw command.
SCRIPT = np.array([.4, .6, .45, -.55])
LOW = np.array([.04, .06, .08, -.95])
HIGH = np.array([.55, .80, .64, -.25])
VALID = range(20000, 20008)
TEST = range(30000, 30064)


def actions(env, params):
    descent, approach, squeeze, width = params
    return geometry_actions(env, False, descend_s=descent, close_s=descent+approach,
                            raise_s=descent+approach+squeeze, closed_width=width,
                            raise_height=env.lift_target+.04)


def episode(env, seed, params=None, policy=None):
    obs, _ = env.reset(seed=seed)
    script = actions(env, params) if policy is None else None
    total = 0.
    while True:
        a = next(script) if script is not None else policy.predict(obs, deterministic=True)[0]
        obs, r, term, trunc, info = env.step(a)
        total += r
        if term or trunc:
            return dict(seed=seed, success=bool(info['success']), grasp_s=info['first_grasp_s'],
                        elapsed_s=info['elapsed_s'], steps=env.steps, reward=total,
                        height_m=info['height_m'], best_lift_m=info['best_lift_m'])


def stats(rows):
    wins = [r for r in rows if r['success']]
    def median(key):
        return float(np.median([r[key] for r in wins])) if wins else None
    return dict(wins=len(wins), episodes=len(rows), grasp_s=median('grasp_s'),
                finish_s=median('elapsed_s'), mean_return=np.mean([r['reward'] for r in rows]))


def ranking(s):
    return (s['wins'] / s['episodes'], -(s['grasp_s'] or np.inf), -(s['finish_s'] or np.inf))


def passed(s):
    return s['wins'] >= .9*s['episodes'] and s['grasp_s'] is not None and s['grasp_s'] <= 1.2


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def init_worker():
    global worker_env
    worker_env = Lift20Env()


def trial(job):
    params, seeds = job
    return [episode(worker_env, int(seed), params=params) for seed in seeds]


def bench(args, folder):
    start = perf_counter()
    rng = np.random.default_rng(args.seed)
    history = []
    target_s = None
    total_steps = 0
    train_s = 0.
    # Measure complete time to validated target separately from learner throughput.
    def record(s):
        nonlocal target_s
        elapsed = perf_counter() - start
        if passed(s) and target_s is None:
            target_s = elapsed
        row = dict(seconds=elapsed, train_steps=total_steps, **s)
        history.append(row)
        print(args.method, row, flush=True)

    with closing(Lift20Env()) as env:
        if args.method == 'ppo':
            import torch
            from stable_baselines3 import PPO
            from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
            torch.set_num_threads(1)
            workers = [Lift20Env]*args.workers
            vec = (DummyVecEnv(workers) if len(workers) == 1 else
                   SubprocVecEnv(workers, start_method='fork'))
            with closing(vec):
                model = PPO('MlpPolicy', vec, seed=args.seed, device='cpu', n_steps=512//len(workers),
                            batch_size=64, n_epochs=4, gamma=.995)
                best = None
                for i in range(args.steps//args.eval_every+1):
                    if i:
                        t = perf_counter()
                        model.learn(args.eval_every, reset_num_timesteps=False)
                        train_s += perf_counter()-t
                        total_steps += args.eval_every
                    current = stats([episode(env, seed, policy=model) for seed in VALID])
                    record(current)
                    score = (*ranking(current), current['mean_return'])
                    if i and (best is None or score > best):
                        best = score
                        model.save(folder/'policy')
                model = PPO.load(folder/'policy', device='cpu')
                rows = [episode(env, seed, policy=model) for seed in TEST]
        else:
            mean = SCRIPT.copy()
            sigma = np.array([.14, .21, .13, .12])
            best_params = mean.copy()
            s = stats([episode(env, seed, params=mean) for seed in VALID])
            record(s)
            best = ranking(s)
            rows = None
            if args.method == 'cem':
                with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('fork'),
                                         initializer=init_worker) as pool:
                    for _ in range(args.rounds):
                        t = perf_counter()
                        candidates = np.clip(rng.normal(mean, sigma, (16, 4)), LOW, HIGH)
                        seeds = rng.integers(0, 16000, size=3)
                        batches = list(pool.map(trial, [(p, seeds) for p in candidates]))
                        total_steps += sum(r['steps'] for b in batches for r in b)
                        scores = [stats(b)['mean_return'] for b in batches]
                        elite = np.argsort(scores)[-4:]
                        mean = candidates[elite].mean(axis=0)
                        sigma = np.maximum(candidates[elite].std(axis=0), [.035,.045,.035,.03])
                        train_s += perf_counter()-t
                        for params in (mean, candidates[elite[-1]]):
                            if args.parallel_eval:
                                batches = pool.map(trial, [(params, [seed]) for seed in VALID])
                                s = stats([b[0] for b in batches])
                            else:
                                s = stats([episode(env, seed, params=params) for seed in VALID])
                            record(s)
                            if ranking(s) > best:
                                best, best_params = ranking(s), params.copy()
                    if args.parallel_eval:
                        batches = pool.map(trial, [(best_params, [seed]) for seed in TEST])
                        rows = [b[0] for b in batches]
            save(folder/'policy.json', dict(descend_s=best_params[0], close_s=sum(best_params[:2]),
                 raise_s=sum(best_params[:3]), closed_width=best_params[3], raise_height=.24))
            if rows is None:
                rows = [episode(env, seed, params=best_params) for seed in TEST]
    save(folder/'test_episodes.json', rows)
    summary = dict(method=args.method, workers=args.workers, seed=args.seed, history=history,
                   parallel_eval=args.parallel_eval, eval_every=args.eval_every if args.method == 'ppo' else None,
                   time_to_validation_target_s=target_s, train_s=train_s, train_steps=total_steps,
                   train_steps_per_s=total_steps/train_s if train_s else None, test=stats(rows),
                   total_wall_s=perf_counter()-start)
    save(folder/'summary.json', summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='history'}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('method', choices=['script','cem','ppo'])
    p.add_argument('--workers', type=int, choices=[1,2,4,8,16], default=8)
    p.add_argument('--parallel-eval', action='store_true', help='Use search workers for CEM validation')
    p.add_argument('--steps', type=int, default=16384)
    p.add_argument('--eval-every', type=int, default=2048, help='PPO validation interval in samples')
    p.add_argument('--rounds', type=int, default=4)
    p.add_argument('--seed', type=int, default=3)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.steps < 2048 or args.steps % 2048 or args.rounds < 1:
        p.error('steps must be a multiple of 2048 and rounds must be positive')
    if args.eval_every < 512 or args.eval_every % 512 or args.steps % args.eval_every:
        p.error('eval-every must be a multiple of 512 dividing steps')
    args.output.mkdir(parents=True, exist_ok=False)
    bench(args, args.output)


if __name__ == '__main__':
    main()
