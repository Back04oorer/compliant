"""Fit a small correction to a PPO action head using only offline MuJoCo training rollouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil

import numpy as np
import torch

from .gpu_policy import load_actor
from .open_first_eval import evaluate, init_audit
from .open_first_ppo import OpenFirstEnv
from .run_record import write_json


def hold_feature(policy):
    env = OpenFirstEnv()
    inputs, labels = [], []
    for seed in range(775920, 775928):
        obs, _ = env.reset(seed=seed)
        while not env.done:
            height = env.data.body(env.box_body).xpos[2] - env.start_z
            inputs.append(obs.copy())
            labels.append(np.clip((height-.15)/.07, 0., 1.))
            obs, *_ = env.step(policy.predict(obs)[0])
    with torch.no_grad():
        features = policy.mlp_extractor.policy_net(torch.tensor(np.stack(inputs))).numpy()
    x = np.c_[features, np.ones(len(features))]
    y = np.asarray(labels)
    weights = np.where(y <= .001, 5., 1.)
    # The fitted feature is folded into the existing linear output head.
    gram = x.T @ (weights[:, None] * x)
    return np.linalg.solve(gram + .05*np.eye(x.shape[1]), x.T @ (weights*y))


def rank(rows):
    ordered = [r for r in rows if r['ordered'] and not (r['table'] or r['top_touch'])]
    steady = [r for r in ordered if r['stationary_finish_s'] is not None]
    return (sum(r['passed'] for r in steady), len(steady), len(ordered),
            sum(r['lift_s'] is not None for r in rows), -sum(r['stationary_finish_s'] for r in steady))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    rng = np.random.default_rng(935440)
    torch.set_num_threads(1)
    direction = hold_feature(load_actor(args.parent))
    center = np.zeros(5)
    best_path = args.parent
    history = []
    with ProcessPoolExecutor(12, initializer=init_audit) as pool:
        for generation in range(3):
            offsets = [np.zeros(5), center]
            scale = .7**generation * np.array([.08,.08,.09,.025,.055])
            offsets.extend(center + rng.normal(size=(12,5))*scale)
            candidates = []
            for k, offset in enumerate(offsets):
                actor = load_actor(args.parent)
                with torch.no_grad():
                    layer = actor.action_net
                    layer.weight.add_(torch.tensor(np.outer(offset, direction[:-1]), dtype=layer.weight.dtype))
                    layer.bias.add_(torch.tensor(offset*direction[-1], dtype=layer.bias.dtype))
                path = args.out/f'g{generation}_{k}.pt'
                torch.save(dict(policy=actor.state_dict(), simulation_profile='SpatialCubeEnv',
                                steps=actor.num_timesteps, training_experiment='hold_head_search'), path)
                candidates.append(path)
            seeds = range(735200+100*generation,735208+100*generation)
            def assess(ids, seed_range):
                jobs = [(s,candidates[k],None,None,None,None) for k in ids for s in seed_range]
                rows = list(pool.map(evaluate,jobs))
                n = len(seed_range)
                return {k:rank(rows[i*n:(i+1)*n]) for i,k in enumerate(ids)}
            train = assess(range(len(offsets)), seeds)
            finalists = sorted(train, key=train.get, reverse=True)[:3]
            val = assess(sorted(set([0,1]+finalists)), range(734800,734816))
            index = max(val, key=val.get)
            center, best_path = offsets[index], candidates[index]
            history.append(dict(generation=generation, parent=str(args.parent), selected=str(best_path),
                                offset=center.tolist(), validation=val))
            write_json(args.out/'search.json',history)
            print(generation, best_path, val[index], flush=True)
    shutil.copyfile(best_path,args.out/'student.pt')


if __name__ == '__main__':
    main()
