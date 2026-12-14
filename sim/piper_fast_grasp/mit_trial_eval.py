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
from .mit_student import FIT_SHA256, PROFILE, MitStudent, digest, load
from .run_record import write_json
from .timed_eval import timings
from .train_mit_student import Plant, StressPlant, audit_groups


def initialize(gripper, fit, checkpoint, stress):
    global plant, controller
    kind = StressPlant if stress else Plant
    kind.gripper_config = gripper
    actor = load(checkpoint)
    plant = kind(control_hz=actor.control_hz, scene_name=actor.scene_name)
    plant.apply_arm_fit(fit)
    controller = MitStudent(actor, plant)


def run(case):
    return trial_episode(plant, controller, case)


def trial_episode(p, ctrl, case, *, camera=None):
    """Optionally plug in RGB-D tracking, with no true-pose fallback on missing frames."""
    options = {}
    if 'layout' in case:
        options.update(box_xy_yaw=case['layout'], bias_xy=case['bias_xy'])
    p.reset(seed=case['seed'], options=options)
    ctrl.progress = None
    area = SimpleNamespace(center=np.r_[p.layout_center, p.surface+.020], half_span=np.array([.025, .045]))
    clock = SimpleNamespace(now=10.)
    clock.monotonic = lambda: clock.now
    state = SimpleNamespace(ready=True, js_ready=False, effort=0.)
    packet = {}

    def rpc(op, **kw):
        if op == 'start':
            assert kw['profile'] == PROFILE
            assert kw.get('control_hz', 50) == p.control_hz
            return [*state.q, state.width]
        if op == 'target':
            packet.update(kw)
            target = np.array(kw['target'])
            gap = student_trial.jaw_gap_limit(target[7], state.width, fast_close=ctrl.fast_close)
            if (abs(target[7]-state.width) > gap
                    or abs(target[7]-p.target[7]) > .16*p.period+1e-8 or not 0 <= target[7] <= .1):
                raise ValueError("Command outside bridge limits")
            p.target = target
        if op == 'hold':
            assert kw['keep_target']

    trial = student_trial.StudentTrial(ctrl, area, rpc)
    report = dict(seed=case['seed'], started=False, measured_s=None, success=False)
    with patch.object(student_trial, 'time', clock):
        for i in range(ctrl.max_steps+1):
            state.q, state.width = p.feedback()
            state.qd = p.data.qvel[p.dofs]
            try:
                if camera is None:
                    pose = p.seen.astype(float)
                    pose[:2] += p.bias
                elif p.new_camera_frame(i):
                    pose = camera(i)
                if not i:
                    state.stamp = clock.now
                    trial.start("run", state, pose, clock.now)
                    report['started'] = True
                clock.now += p.period
                state.stamp = clock.now
                if p.new_camera_frame(i):
                    stamp = clock.now
                trial.tick(state, pose, stamp)
            except ValueError as error:
                return dict(report, error=str(error))
            if trial.mode == 'done':
                break
            if camera is None:
                assert packet['action_id'] == i+1
            # During short visual dropouts the hardware keeps the last acknowledged target.
            if not packet:
                return dict(report, error='No initial target')
            _, _, _, _, info = p.step(packet['action'])
            if info['lost']:
                return dict(report, error='lost')
            # Keep stepping past the 1 kHz training end to let the 30 Hz
            # visual checker see both endpoints of its one-second window.
            p.done = False
    if not trial.status.startswith("Measured"):
        return dict(report, error=trial.status)
    report['measured_s'] = round(p.steps*p.period, 3)
    # The last acknowledged eight values stay fixed after the bridge hold.
    for _ in range(round(1/p.period)):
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
    report['success'] = bool(metrics['stationary_finish_s'] is not None and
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
    jobs = audit_groups(load(args.output/'student.pt').scene_name, args.source)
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
