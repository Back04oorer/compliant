"""Replay saved MIT Student trajectories without opening a ROS node, CAN or camera."""
import argparse
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


def check_inference(data, clock):
    from sim.piper_fast_grasp import mit_student, student_trial
    ctrl = mit_student.MitStudent(mit_student.load())
    area = SimpleNamespace(center=np.r_[ctrl.env.layout_center, .020], half_span=np.array([.025, .045]))
    state = SimpleNamespace(ready=True, js_ready=False, effort=0.)
    sent = []

    def rpc(op, **kw):
        if op == 'start':
            assert kw['profile'] == 'mit_sysid_121443_v3'
            return [*state.q, state.width]
        if op == 'target':
            index = len(sent)
            np.testing.assert_allclose(kw['target'], data['target'][index], atol=2e-6, rtol=0)
            np.testing.assert_allclose(kw['action'], data['action'][index], atol=2e-5, rtol=0)
            sent.append(kw['target'])
        if op == 'hold':
            assert kw['keep_target']

    trial = student_trial.StudentTrial(ctrl, area, rpc)
    with patch.object(student_trial, 'time', clock):
        for index, (qpos, pose) in enumerate(zip(data['qpos'], data['pose'])):
            state.q = qpos[ctrl.env.qa].tolist()
            state.width = float(np.clip(qpos[-2]-qpos[-1], 0., .1))
            state.qd = data['qd'][index].tolist()
            if index == 0:
                state.stamp = clock.now
                trial.start('run', state, pose, clock.now)
            clock.now += .020
            state.stamp = clock.now
            if index == 0 or index*30//50 != (index-1)*30//50:
                image_time = clock.now
            trial.tick(state, pose, image_time)
            if trial.mode == 'done':
                break
    return dict(accepted=len(sent), status=trial.status)


def check_bridge(data, clock):
    import student_policy_bridge as bridge
    import student_right_bridge
    from student_feedback import Feedback
    from student_start_pose import StartPath

    state = Feedback([], [], 0., 0., True, clock.now)
    modes = []

    def publish(target, stamp, fb, *, mode):
        assert mode == 'timed_mit'
        student_right_bridge.validate(target, stamp, fb, change_mode=True, timed=True)
        modes.append(mode)

    policy = bridge.PolicyJS(lambda: state, publish, StartPath(reserve_cube=False), lambda *a, **k: None)
    with patch.object(bridge, 'time', clock), patch.object(student_right_bridge, 'time', clock):
        for index, (qpos, target) in enumerate(zip(data['qpos'], data['target'])):
            state.q = qpos[-9:-2].tolist()
            state.width = float(np.clip(qpos[-2]-qpos[-1], 0., .1))
            state.qd = data['qd'][index].tolist()
            if index == 0:
                policy.enter('mit_sysid_121443_v3')
            clock.now += .020
            state.stamp = clock.now
            policy.target(dict(target=target, image_time=clock.now))
        with redirect_stderr(StringIO()):
            policy.hold('offline', keep_target=True)
    assert len(modes) == len(data['target'])+2
    return dict(accepted=len(modes)-2, status='MIT')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('side', choices=['bridge', 'inference'])
    parser.add_argument('traces', nargs='+', type=Path)
    args = parser.parse_args()
    check = check_bridge if args.side == 'bridge' else check_inference
    for path in args.traces:
        clock = SimpleNamespace(now=10.)
        clock.monotonic = lambda: clock.now
        with np.load(path) as saved:
            data = dict(saved)
        try:
            row = check(data, clock)
        except ValueError as error:
            row = dict(blocked=str(error), step=round((clock.now-10.)/.02))
        print(json.dumps(dict(trace=path.name, **row), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
