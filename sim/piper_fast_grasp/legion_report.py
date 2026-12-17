"""Build a compact, reproducible report for the frozen-policy calibration study."""
import argparse
import json
from pathlib import Path

import numpy as np

from .legion_data import digest
from .legion_observer import V7, V7_DIGEST
from .mit_fp_vision import FIT
from .mit_student import FIT_SHA256


def summarize(rows):
    def count(key):
        return sum(bool(r.get(key)) for r in rows)
    def med(key):
        vals = [r[key] for r in rows if r.get(key) is not None and r.get('trigger_ms') is not None]
        return round(float(np.median(vals)),3) if vals else None
    def complete(r):
        return (r['success'] and r.get('trigger_ms') is not None and not r.get('prior_active')
                and r.get('local_yield_mm',0)>12 and r.get('local_return_s') is not None
                and r.get('release_to_grasp_s') is not None)
    return dict(n=len(rows), success=count('success'), early=count('prior_active'), active=count('ever_active'),
                full_load=sum(r['applied_ticks']==r['duration'] for r in rows if r['case']!='clean'),
                triggered=sum(r.get('trigger_ms') is not None for r in rows), sustained=count('active_to_release'),
                return_to_start=sum(r.get('local_return_s') is not None for r in rows),
                return_to_anchor=sum(r.get('return_to_anchor_s') is not None for r in rows if not r.get('prior_active')),
                grasp_after_release=sum(r['success'] and r.get('release_to_grasp_s') is not None for r in rows),
                complete=sum(complete(r) for r in rows),
                trigger_ms=med('trigger_ms'), trigger_drift_mm=med('trigger_drift_mm'), anchor_drift_mm=med('anchor_drift_mm'))


def group(rows):
    data = {}
    for kind in sorted(set(r['kind'] for r in rows)):
        samples = [r for r in rows if r['kind']==kind]
        clean = [r for r in samples if r['case']=='clean']
        other = [r for r in samples if r['case']!='clean']
        assert len(clean)*6==len(other)
        data[kind] = dict(clean=summarize(clean),push=summarize(other),
                          by_n={n:summarize([r for r in other if r['case']==f'touch{n}'])
                                for n in [2,5,10,14,18,20]})
    return data


def main(root):
    if digest(V7)!=V7_DIGEST or digest(FIT)!=FIT_SHA256:
        raise ValueError('PPO or identified MIT parameters have changed')
    fixed,var = [[json.loads(line) for line in (root/name).read_text().splitlines()]
                 for name in ('anchor.jsonl','variable.jsonl')]
    for logs,n in ((fixed,392),(var,504)):
        assert len(logs)==n and len({(r['seed'],r['case'],r['kind']) for r in logs})==n
        expected = {}
        for r in logs:
            key = r['seed'],r['case']
            params = r['duration'],r['onset'],r['layout'],r.get('force_xyz')
            assert expected.setdefault(key,params)==params, 'Unpaired test'
    report = dict(sha256=dict(v7=digest(V7),fit=digest(FIT),candidate=digest(root/'aug05c3/observer.pt')),
                  estimator=json.loads((root/'confirmed.json').read_text()),
                  demo=group([r for r in fixed if r['seed']<356000]),
                  fixed=group([r for r in fixed if r['seed']>=356000]), variable=group(var))
    for key in ['fixed','variable']:
        print(key,report[key]['candidate']['push'])
    (root/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    main(cli.parse_args().root)
