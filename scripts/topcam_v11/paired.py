"""Paired CPU MuJoCo tests using the exact packaged J policy and delayed feedback."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]/'topcam_v8'))
import audit
from sim.piper_fast_grasp.continuous_policy import STUDENT

ROOT = Path(__file__).resolve().parents[2]/'outputs/pose_student'


class Simulated(audit.live.LegionStudent):
    yielding = False  # Old audit counter only. Continuous policies have no such state.


def run(job):
    row, cadence, axis, force, onset, duration, control = job
    trajectory = []
    class Candidate(Simulated):
        def __init__(self, base):
            super().__init__(STUDENT)
            if control:
                self.weights.zero_()

    with patch.object(audit.live, 'LegionStudent', Candidate):
        result = audit.episode(ROOT/'legion_observer_08', row['seed'], axis, force, duration, onset,
                               14, cadence['tau_ms'], registration=row, delay=round(cadence['delay_ms']/14),
                               camera_lag=80, verify=True, cadence=cadence, trace=trajectory)
    return dict(control=control, path=[[r['ms'], *r['xyz_mm']] for r in trajectory], **result)


def main(out, count, start):
    torch.set_num_threads(1)
    rows = json.loads((ROOT/'timing_10/poses/unseen.json').read_text())['records'][start:start+count]
    assert len(rows) == count
    clocks = [r for r in json.loads((ROOT/'timing_10/fit.json').read_text()) if r['group']=='P']
    jobs = []
    for i, row in enumerate(rows):
        assert 'estimate' in row
        for duration in [0,14,72,143]:
            for control in [True, False]:
                jobs.append((row, clocks[(i+i//6)%2], (i//2)%3, (5,10,18,2,14,20)[(i//6+i%6)%6]*(-1)**i
                             if duration else 0, (14,31,50)[(i//6+i//2)%3], duration, control))
    with ProcessPoolExecutor(10, mp_context=mp.get_context("fork")) as pool:
        results = list(pool.map(run, jobs))
    out.write_text(json.dumps(results, ensure_ascii=False))
    for duration in [0,14,72,143]:
        group = [r for r in results if r['duration']==duration]
        for control in [True, False]:
            cases = [r for r in group if r['control']==control]
            print(duration*14, 'base' if control else 'PPO', sum(r['success'] for r in cases), len(cases),
                  Counter(r['result'] for r in cases if not r['success']).most_common(3))
        if duration:
            diff = []
            for a,b in zip(group[::2], group[1::2]):
                end = 14*(a['onset']+duration)
                if min(a['path'][-1][0], b['path'][-1][0]) < end:
                    continue
                axis = 'XYZ'.index(a['axis'])+1
                def pos(r):
                    return np.array([v[axis] for v in r['path'] if 14*r['onset']<=v[0]<end])
                diff.append((pos(b)-pos(a)).mean()*np.sign(a['newtons']))
            print('Extra mm along force (mean over shared full pulses)', len(diff), round(np.mean(diff),3))


if __name__ == '__main__':
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv)>3 else 0)
