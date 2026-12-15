"""Select checkpoints on one CPU set, then run matched held-out pulse experiments."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from . import compliant_eval as audit
from .mit_student import digest
from .run_record import write_json

CHECKS = {'extended': (1, 8, 16, 24, 32), 'train': (32, 48, 64)}
VARIANTS = ('soft', 'strong', 'push')
SELECTION = ('clean', 'low10', 'long')
HOLDOUT = ('clean', 'early', 'low6', 'low10', 'low14', 'long', 'lift')


def rank(rows):
    """A missing response trace incurs 20 mm, including failure before release."""
    groups = audit.summary(rows)
    success = sum(r['success'] for r in rows)
    errors = [r.get('spring_rmse_mm', 20.) for r in rows if r['case'] != 'clean']
    mean_error = float(np.mean(errors))
    return dict(score=success-.3*mean_error, success=success, rmse=mean_error,
                triggers=sum(any(r['options']) for r in rows),
                **{case: groups[case]['success'] for case in SELECTION})


def initialize():
    torch.set_num_threads(1)
    audit.initialize(audit.BASE, None)


def evaluate(job):
    policy, seed, cases = job
    audit.ctrl = audit.controller(audit.BASE, policy, audit.env)
    return audit.run(seed, cases)


def checked_rows(report, policy, first, count, cases):
    keys = [(i, case) for i in range(first, first+count) for case in cases]
    if ('policy' not in report or report['policy'] != audit.policy_id(policy)
            or report.get('base') != digest(audit.BASE)
            or [(r['seed'], r['case']) for r in report.get('rows', [])] != keys):
        raise ValueError('Incompatible cached policy, Student or test set')
    return report['rows']


def measure(pool, path, policy, first, count, cases):
    if path.exists():
        return checked_rows(json.loads(path.read_text()), policy, first, count, cases)
    jobs = [(policy, i, cases) for i in range(first, first+count)]
    rows = [row for group in pool.map(evaluate, jobs) for row in group]
    stats = audit.summary(rows)
    result = dict(policy=audit.policy_id(policy), base=digest(audit.BASE), summary=stats, rows=rows)
    if cases == SELECTION:
        result['selection'] = rank(rows)
    write_json(path, result)
    print(path.stem, {k: v['success'] for k, v in stats.items()}, flush=True)
    return rows


def sweep(directory, pool):
    valid = directory/'valid'
    valid.mkdir(exist_ok=True)
    choices = {}
    for name in VARIANTS:
        for family, iterations in CHECKS.items():
            scores = []
            for it in iterations:
                policy = directory/family/f'{name}_{it:03}.pt'
                rows = measure(pool, valid/f'{family}_{policy.stem}.json', policy, 318000, 24, SELECTION)
                scores.append(dict(path=str(policy.relative_to(directory)), **rank(rows)))
            choices[f'{family}_{name}'] = max(scores, key=lambda row: row['score'])
    best = max((key for key in choices if not key.endswith('_push')), key=lambda key: choices[key]['score'])
    selected = directory/choices[best]['path']
    write_json(directory/'selected.json', dict(variants=choices, best_compliant=best,
                                               path=choices[best]['path'], sha256=digest(selected)))
    print('Selected', selected, flush=True)
    controls = {'base': None, 'rule': audit.RULE}
    models = {name: directory/choices[name]['path'] for name in sorted(choices, key=lambda k: k != best)}
    for name, policy in (controls | models).items():
        measure(pool, directory/f'{name}.json', policy, 316000, 48, HOLDOUT)
    for first in (313000, 315000):
        for name, policy in [('base', None), ('selected', selected)]:
            measure(pool, directory/f'{name}_{first//1000}.json', policy, first, 48, ('clean', 'prior'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn'), initializer=initialize) as pool:
        sweep(args.directory, pool)
