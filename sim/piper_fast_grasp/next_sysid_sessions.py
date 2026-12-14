"""Fit all seven joints on earlier NEXT sessions and evaluate a later recording."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import h5py
import mujoco as mj
import numpy as np
import scipy

from . import next_sysid as sid


def load_sessions(train_paths, test_path):
    episodes, groups = [], {}
    binding = None
    for path in [*train_paths, test_path]:
        with h5py.File(path) as f:
            if binding is None:
                binding = f.attrs['binding']
            if binding != f.attrs['binding']:
                raise ValueError("Mixed arm bindings")
        batch = sid.read_h5(path)
        if episodes and batch[0].t[0] <= episodes[-1].t[-1]:
            raise ValueError("Recordings overlap or are not in chronological order")
        if path.stem in groups:
            raise ValueError("Duplicate session name")
        groups[path.stem] = tuple(range(len(episodes), len(episodes)+len(batch)))
        episodes.extend(replace(e, name=f'{path.stem}/{e.name}') for e in batch)
    test = groups[test_path.stem]
    train = tuple(range(test[0]))
    return episodes, groups, train, test


def evaluate(replay, groups, train, test, previous, p, output):
    cases = dict(project_pd=sid.nominal(sid.ARM_KP, sid.ARM_KD), previous=previous,
                 previous_j1_project=dict(previous, kp=np.r_[sid.ARM_KP[0], previous['kp'][1:]],
                                          kv=np.r_[sid.ARM_KD[0], previous['kv'][1:]]),
                 identified=p)
    eps = replay.episodes
    limits = np.array([replay.model.joint(f'joint{i}').range for i in range(1, 8)])
    def outside(q):
        return ((q < limits[:, 0]) | (q > limits[:, 1])).sum(axis=0)

    coverage = {}
    for e in eps:
        coverage[e.name] = dict(n=len(e.t), min_deg=np.rad2deg(e.q.min(0)),
                                max_deg=np.rad2deg(e.q.max(0)), span_deg=np.rad2deg(np.ptp(e.q, axis=0)),
                                active_s=(np.abs(e.v) > .05).sum(0)*sid.DT,
                                measured_outside=outside(e.q), commanded_outside=outside(e.u))
    (output/'coverage.json').write_text(sid.to_json(coverage))
    clear = tuple(i for i in test if not (outside(eps[i].q).any() or outside(eps[i].u).any()))
    splits = dict(groups, train=train, test=test, test_moving=test)
    if clear:
        splits['test_clear'] = clear
    splits.update({e.name:(i,) for i, e in enumerate(eps)})
    metrics, traces = {}, {}
    for name, pars in cases.items():
        series = [sid.errors(replay, e, sim)
                  for e, sim in zip(eps, replay.simulate(pars, train+test))]
        metrics[name] = {key:sid.summarize(series, eps, ids, key == 'test_moving')
                         for key, ids in splits.items()}
        for i, (e, s) in enumerate(zip(eps, series)):
            if i not in test:
                continue
            for key, a in dict(time_ns=e.t, measured_q=e.q, commanded_q=e.u,
                               real_fk=s['real_xyz']).items():
                traces[f'{e.name}/{key}'] = a
            for key in ('sim_q', 'sim_xyz', 'pos_mm', 'angle_deg'):
                traces[f'{e.name}/{name}/{key}'] = s[key]
        print(name, 'test', sid.to_json(metrics[name]['test']))
    (output/'metrics.json').write_text(sid.to_json(metrics))
    np.savez_compressed(output/'replay.npz', **traces)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train', type=Path, nargs='+', required=True)
    ap.add_argument('--test', type=Path, required=True)
    ap.add_argument('--previous', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--jobs', type=int, default=12)
    ap.add_argument('--iters', type=int, default=40)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    episodes, groups, train, test = load_sessions(args.train, args.test)
    replay = sid.Replay(episodes)
    previous = json.loads(args.previous.read_text())['parameters']
    paths = [*args.train, args.test, args.previous, sid.D435_CUBE, sid.URDF,
             Path(sid.__file__), Path(sid.__file__).with_name('model.py'), Path(__file__)]
    hashes = {f.name:sid.sha256(f) for f in paths}
    p, result = sid.fit(replay, args.jobs, args.iters, train=train, fit_j1=True)
    record = dict(parameters=p, optimizer=result, engine=mj.__version__,
                  scipy=scipy.__version__, numpy=np.__version__, h5py=h5py.__version__,
                  note='Offline equivalent model only. Do not send these values to hardware.',
                  train=train, test=test, frozen_joints=[], sessions=groups,
                  samples=[len(e.t) for e in episodes], episodes=[e.name for e in episodes],
                  jobs=args.jobs, max_iters=args.iters, dt=sid.DT,
                  physics_dt=replay.model.opt.timestep, sha256=hashes)
    (args.output/'fit.json').write_text(sid.to_json(record))
    evaluate(replay, groups, train, test, previous, p, args.output)


if __name__ == '__main__':
    main()
