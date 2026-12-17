"""Score an impedance_sweep folder, keeping missed triggers and flagged cases."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .impedance import SOFT


def batches(folder, config, force):
    groups = []
    for first in range(0, config['poses'], config['batch']):
        with np.load(folder/f'f{force:02}_{first:04}.npz') as data:
            groups.append(dict(data))
    merged = {name: np.concatenate([g[name] for g in groups], axis=-1) for name in groups[0]}
    n = config['poses']
    expected = np.full(n, force) if force else np.arange(n) % 2 * 30
    np.testing.assert_allclose(merged['force'], expected)
    for key in ('adaptive', 'fixed', 'k'):
        a = merged[key]
        if a.shape != (600 if force else 300, n) or not np.isfinite(a).all():
            raise ValueError(f'Bad {key} array for {force} N')
    return merged


def metrics(data):
    hard = data['k'] > SOFT + 1e-6
    rises = hard & ~np.vstack((np.zeros_like(hard[:1]), hard[:-1]))
    after = rises[100:]
    second = after & (after.cumsum(0) == 2)
    fixed, adaptive = data['fixed'], data['adaptive']
    return dict(peak_mm=adaptive[50:100].max(0), fixed_peak_mm=fixed[50:100].max(0),
                fixed2_mm=fixed[299], adaptive2_mm=adaptive[299],
                fixed5_mm=fixed[599], adaptive5_mm=adaptive[599],
                trigger_ms=np.where(after.any(0), after.argmax(0)*10, -1),
                second_ms=np.where(second.any(0), second.argmax(0)*10, -1),
                early=hard[:100].any(0), hard5=hard[599], retrigger=after.sum(0) > 1,
                limit=data['fixed_limit'] | data['adaptive_limit'],
                low=data['fixed_low'] | data['adaptive_low'])


def summarize(m):
    result = dict(n=len(m['peak_mm']))
    for key in ('peak_mm', 'fixed_peak_mm', 'fixed2_mm', 'adaptive2_mm', 'fixed5_mm', 'adaptive5_mm'):
        for pct in (50, 95, 100):
            result[f'{key}_p{pct}'] = round(float(np.percentile(m[key], pct)), 4)
    delay = m['trigger_ms']
    repeat = m['second_ms']
    delta = m['fixed2_mm'] - m['adaptive2_mm']
    clean = ~(m['limit'] | m['low'])
    result.update(trigger=int((delay >= 0).sum()),
                  delay_ms=float(np.median(delay[delay >= 0])) if (delay >= 0).any() else None,
                  second_ms=float(np.median(repeat[repeat >= 0])) if (repeat >= 0).any() else None,
                  better2=int((delta > .01).sum()), worse2=int((delta < -.01).sum()),
                  max_peak_delta_mm=float(np.max(np.abs(m['peak_mm']-m['fixed_peak_mm']))),
                  clean_n=int(clean.sum()))
    for key in ('early', 'hard5', 'retrigger', 'limit', 'low'):
        result[key] = int(m[key].sum())
    for key in ('fixed2_mm', 'adaptive2_mm'):
        result['clean_'+key] = round(float(np.median(m[key][clean])), 4) if clean.any() else None
    return result


def analyze(folder):
    cfg = json.loads((folder/'config.json').read_text())
    with np.load(folder/'poses.npz') as poses:
        xyz, q, direction = poses['xyz'], poses['q'], poses['direction']
    if len(np.unique(np.floor(xyz/.03), axis=0)) != cfg['poses']:
        raise ValueError('Expected one pose per cell')
    np.testing.assert_allclose(np.linalg.norm(direction, axis=1), 1)
    results = {}
    with (folder/'trials.csv').open('w', newline='') as output:
        writer = csv.writer(output)
        for i, force in enumerate(cfg['forces']):
            m = metrics(batches(folder, cfg, force))
            results[force] = summarize(m)
            if i == 0:
                writer.writerow(['force_n', 'pose_id', 'x_m', 'y_m', 'z_m', 'ux', 'uy', 'uz',
                                 *(f'q{j+1}_rad' for j in range(7)), *m])
            for j, values in enumerate(zip(*m.values())):
                writer.writerow([force, j, *xyz[j], *direction[j], *q[j], *values])
    checks = {}
    if len(cfg['forces']) > 1:
        control = batches(folder, cfg, 0)
        hard = (control['k'] > SOFT + 1e-6).any(0)
        for force in (0, 30):
            take = np.isclose(control['force'], force)
            checks[force] = dict(n=int(take.sum()), elevated=int(hard[take].sum()),
                                 limit=int((control['fixed_limit'] | control['adaptive_limit'])[take].sum()),
                                 low=int((control['fixed_low'] | control['adaptive_low'])[take].sum()))
    summary = dict(pulses=results, control=checks,
                   min_m=xyz.min(0).tolist(), max_m=xyz.max(0).tolist())
    (folder/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print('N   peak    fixed2    adaptive2    p95    triggers   early   limit   low   hard5')
    for force, row in results.items():
        print(force, *(row[k] for k in ('peak_mm_p50', 'fixed2_mm_p50', 'adaptive2_mm_p50',
                                        'adaptive2_mm_p95', 'trigger', 'early', 'limit', 'low', 'hard5')))
    print('controls', checks)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    analyze(parser.parse_args().folder)
