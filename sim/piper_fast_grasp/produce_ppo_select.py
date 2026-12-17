"""Rank frozen PPO updates by sustained completion, then speed on separate validation seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

from . import produce_ppo as ppo


def select(pool, out, seed, sessions, count):
    checkpoints = sorted(p for p in out.glob('ppo_???.pt') if p.name != 'ppo_000.pt')
    if not checkpoints:
        raise ValueError('No trained PPO checkpoints')
    jobs = [(ppo.load(path), i, count, False) for path in checkpoints
            for i in range(seed, seed+sessions)]
    runs = iter(pool.map(ppo.episode, jobs))
    scores = {}
    for path in checkpoints:
        batch = [next(runs)[0] for _ in range(sessions)]
        stats = ppo.summary(batch)
        scores[path.name] = (stats['complete'], stats['passed'], -stats['seconds'])
        print(path.name, stats, flush=True)
        (out/f'long_{path.stem}.json').write_text(json.dumps(dict(summary=stats, runs=batch)))
    chosen = max(scores, key=scores.get)
    result = dict(seed=seed, sessions=sessions, count=count, scores=scores, chosen=chosen)
    (out/'selection.json').write_text(json.dumps(result, indent=2))
    (out/'long.pt').write_bytes((out/chosen).read_bytes())
    print('selected', chosen)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ppo.DEFAULT_OUT)
    p.add_argument('--seed', type=int, default=84000)
    p.add_argument('--sessions', type=int, default=8)
    p.add_argument('--count', type=int, default=60)
    p.add_argument('--workers', type=int, default=12)
    args = p.parse_args()
    if min(args.sessions, args.count, args.workers) < 1 or args.seed < 0:
        p.error('Expected positive counts and nonnegative seed')
    with ProcessPoolExecutor(args.workers, initializer=ppo.initialize, mp_context=mp.get_context('spawn')) as pool:
        select(pool, args.out, args.seed, args.sessions, args.count)
