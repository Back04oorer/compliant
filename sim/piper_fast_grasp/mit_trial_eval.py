"""Drive the fitted plant through the real StudentTrial state machine and a local mock RPC."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from . import student_trial
from .mit_student import FIT_SHA256, MAX_STEPS, PROFILE, MitStudent, digest, load
from .run_record import write_json
from .timed_eval import timings
from .train_mit_student import Plant, StressPlant, cases


def initialize(gripper, fit, checkpoint, stress):
    global plant, controller
    kind = StressPlant if stress else Plant
    kind.gripper_config = gripper
    plant = kind()
    plant.apply_arm_fit(fit)
    controller = MitStudent(load(checkpoint))


def run(case):
    options = {}
    if 'layout' in case:
        options.update(box_xy_yaw=case['layout'], bias_xy=case['bias_xy'])
    p = plant
    p.reset(seed=case['seed'], options=options)
    ctrl = controller
    ctrl.progress = None
    area = SimpleNamespace(center=np.r_[p.layout_center, .020], half_span=np.array([.025, .045]))
    clock = SimpleNamespace(now=10.)
    clock.monotonic = lambda: clock.now
    state = SimpleNamespace(ready=True, js_ready=False, effort=0.)
    packet = {}

    def rpc(op, **kw):
        if op == 'start':
            assert kw['profile'] == PROFILE
            return [*state.q, state.width]
        if op == 'target':
            packet.update(kw)
            target = np.array(kw['target'])
            if (np.max(abs(target[:7]-state.q)) > .060 or abs(target[7]-state.width) > .008
                    or abs(target[7]-p.target[7]) > .00320001 or not 0 <= target[7] <= .1):
                raise ValueError("Command outside bridge limits")
            p.target = target
        if op == 'hold':
            assert kw['keep_target']

    trial = student_trial.StudentTrial(ctrl, area, rpc)
    report = dict(seed=case['seed'], started=False, measured_s=None, success=False)
    with patch.object(student_trial, 'time', clock):
        for i in range(MAX_STEPS+1):
            state.q = p.q
            state.width = float(np.clip(p.width, 0, .1))
            if isinstance(p, StressPlant):
                state.q = np.deg2rad(np.round(np.rad2deg(state.q), 3))
                state.width = round(state.width, 6)
            state.qd = p.data.qvel[p.dofs]
            pose = p.seen.astype(float)
            pose[:2] += p.bias
            try:
                if not i:
                    state.stamp = clock.now
                    trial.start("run", state, pose, clock.now)
                    report['started'] = True
                clock.now += student_trial.PERIOD
                state.stamp = clock.now
                if not i or i*30//50 != (i-1)*30//50:
                    stamp = clock.now
                trial.tick(state, pose, stamp)
            except ValueError as error:
                return dict(report, error=str(error))
            if trial.mode == 'done':
                break
            assert packet['action_id'] == i+1
            _, _, _, _, info = p.step(packet['action'])
            if info['lost']:
                return dict(report, error='lost')
            # Keep stepping past the 1 kHz training end to let the 30 Hz
            # visual checker see both endpoints of its one-second window.
            p.done = False
    if not trial.status.startswith("Measured"):
        return dict(report, error=trial.status)
    report['measured_s'] = round(p.steps*student_trial.PERIOD, 3)
    # The last acknowledged eight values stay fixed after the bridge hold.
    for _ in range(round(1/student_trial.PERIOD)):
        p.step(packet['action'])
        p.done = False
    metrics = timings(p)
    last = p.samples[-1001:]
    positions = np.stack([s[2] for s in last])
    report['end_lift_m'] = float(positions[-1, 2]-p.start_z)
    report['hold_span_m'] = float(np.linalg.norm(np.ptp(positions, axis=0)))
    report['contact_all'] = bool(all(s[1] for s in last))
    report['min_lift_m'] = float(positions[:, 2].min()-p.start_z)
    report['stationary_finish_s'] = metrics['stationary_finish_s']
    report['success'] = bool(metrics['stationary_finish_s'] is not None and p.ordered and
                             not p.table_touch and not p.top_touch and report['contact_all'] and
                             report['min_lift_m'] >= .2 and report['hold_span_m'] <= .003)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'fit', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--stress', action='store_true')
    args = parser.parse_args()
    if digest(args.fit) != FIT_SHA256:
        raise ValueError('Incorrect identification file')
    torch.set_num_threads(1)
    baseline = json.loads((args.source/'candidate_audit.json').read_text())
    jobs = [('paired48', baseline[24:72]), ('recorded', baseline[72:]), ('unseen96', cases(214000, 96))]
    init = (args.source/'student_right_gripper.json', json.loads(args.fit.read_text())['parameters'],
            args.output/'student.pt', args.stress)
    with ProcessPoolExecutor(args.workers, initializer=initialize, mp_context=mp.get_context('fork'),
                             initargs=init) as pool:
        for name, group in jobs:
            rows = list(pool.map(run, group))
            result = dict(n=len(rows), started=sum(r['started'] for r in rows),
                          measured=sum(r['measured_s'] is not None for r in rows),
                          post_hold=sum(r['success'] for r in rows))
            print(name, result, flush=True)
            prefix = 'stress_trial_' if args.stress else 'trial_'
            write_json(args.output/(prefix+name+'.json'), dict(summary=result, rows=rows))


if __name__ == '__main__':
    main()
