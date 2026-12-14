"""Compare a frozen open-first Student on the exact layouts from a previous audit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import mujoco
import numpy as np
import torch

from . import open_first_eval, open_first_ppo
from .model import D435_CUBE, URDF
from .run_record import write_json


CASES = ('original', 'identified', 'identified_matched_lead')


def init_worker(gripper, parameters):
    global environments
    torch.set_num_threads(1)
    environments = {}
    open_first_eval.AuditEnv.gripper_config = gripper
    for case in CASES:
        env = open_first_eval.AuditEnv()
        if case != 'original':
            env.apply_arm_fit(parameters)
        if case == 'identified_matched_lead':
            env.velocity_feedforward = np.divide(parameters['kv'], parameters['kp'])
        environments[case] = env


def run_trial(job):
    case, inputs, checkpoint, trace = job
    env = environments[case]
    open_first_ppo.env = env
    row = open_first_eval.evaluate((inputs['seed'], checkpoint, inputs['layout'],
                                    inputs['bias_xy'], None, trace))
    if row['layout'] != inputs['layout'] or row['bias_xy'] != inputs['bias_xy']:
        raise RuntimeError('Paired layout or observation bias changed')
    row['best_lift_m'] = env.best_lift
    row['liftoff_s'] = env.first_liftoff_s
    row['steps'] = env.steps
    return row


def stable(row):
    # Audit at 1 kHz. The training reward's finish_s can miss sliding windows.
    return row['stationary_finish_s'] is not None and not (row['table'] or row['top_touch'])


def complete(row):
    return stable(row) and row['ordered']


def summary(rows):
    finished = [r['stationary_finish_s'] for r in rows if complete(r)]
    def median(key, scale=1.):
        values = [r[key] for r in rows if r[key] is not None]
        return float(np.median(values)*scale) if values else None

    return dict(n=len(rows), opened=sum(r['open_s'] is not None for r in rows),
                ordered=sum(r['ordered'] for r in rows), grasp=sum(r['grasp_s'] is not None for r in rows),
                lift=sum(r['first_20cm_s'] is not None for r in rows),
                table=sum(r['table'] for r in rows), top=sum(r['top_touch'] for r in rows),
                stable=sum(map(stable, rows)), complete=len(finished),
                under2=sum(t < 2. for t in finished), median_close_s=median('close_s'),
                median_close_height_mm=median('close_height_m', 1000.),
                median_grasp_s=median('grasp_s'), median_lift_s=median('first_20cm_s'),
                median_finish_s=float(np.median(finished)) if finished else None,
                fastest_s=min(finished, default=None))


def paired(before, after):
    changes = dict(kept=[], lost=[], gained=[], neither=[])
    for a, b in zip(before, after, strict=True):
        if any(a[k] != b[k] for k in ('seed', 'layout', 'bias_xy')):
            raise ValueError('Unmatched trials')
        key = ('kept' if complete(b) else 'lost') if complete(a) else ('gained' if complete(b) else 'neither')
        changes[key].append(a['seed'])
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True,
                        help='Directory with student.pt, candidate_audit.json and student_right_gripper.json')
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()
    checkpoint = args.source/'student.pt'
    audit = args.source/'candidate_audit.json'
    gripper = args.source/'student_right_gripper.json'
    rows = json.loads(audit.read_text())
    expected = [*range(123800, 123824), *range(728400, 728448), 123000, 123000, 123000]
    if [r['seed'] for r in rows] != expected:
        parser.error('Expected the open_first_followup 24 + 48 + 3 audit, in its original order')
    fit = json.loads(args.fit.read_text())
    hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
              for f in (checkpoint, audit, gripper, args.fit, D435_CUBE, URDF)}
    if any(fit['sha256'][f.name] != hashes[f.name] for f in (D435_CUBE, URDF)):
        parser.error('Grasp scene or robot description differs from the identified model')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'inputs.json', dict(sha256=hashes, mujoco=mujoco.__version__,
                                      torch=torch.__version__, numpy=np.__version__,
                                      parameters=fit['parameters'], fit_engine=fit['engine']))
    groups = dict(previous_24=slice(0, 24), fresh_48=slice(24, 72), recorded_3=slice(72, 75))
    results = {'history': rows}
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('fork'),
                             initializer=init_worker, initargs=(gripper, fit['parameters'])) as pool:
        for case in CASES:
            traces = out/case
            traces.mkdir()
            jobs = [(case, row, checkpoint, traces/f'{i:02d}.npz') for i, row in enumerate(rows)]
            results[case] = list(pool.map(run_trial, jobs))
            write_json(out/f'{case}.json', results[case])
            print(case, summary(results[case][groups['fresh_48']]), flush=True)
    stats = {name:{case:summary(data[subset]) for case, data in results.items()}
             for name, subset in groups.items()}
    write_json(out/'summary.json', stats)
    write_json(out/'paired.json', {
        name:{case:paired(results['original'][subset], results[case][subset])
              for case in ('history', *CASES[1:])}
        for name, subset in groups.items() if name != 'recorded_3'})


if __name__ == '__main__':
    main()
