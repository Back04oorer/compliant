"""Replay saved MIT Student trajectories without opening a ROS node, CAN or camera."""
import argparse
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


def check_inference(data, clock, checkpoint=None):
    from sim.piper_fast_grasp import mit_student, student_trial
    ctrl = mit_student.MitStudent(mit_student.load(checkpoint or mit_student.CHECKPOINT))
    if not np.isclose(float(data['dt']), ctrl.period):
        raise ValueError("轨迹与权重控制周期不一致")
    hz = ctrl.control_hz
    area = SimpleNamespace(center=np.r_[ctrl.env.layout_center, .020], half_span=np.array([.025, .045]))
    state = SimpleNamespace(ready=True, js_ready=False, effort=0.)
    sent = []

    def rpc(op, **kw):
        if op == 'start':
            assert kw['profile'] == 'mit_sysid_121443_v5'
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
            clock.now += ctrl.period
            state.stamp = clock.now
            if index == 0 or index*30//hz != (index-1)*30//hz:
                image_time = clock.now
            trial.tick(state, pose, image_time)
            if trial.mode == 'done':
                break
    return dict(accepted=len(sent), status=trial.status)


def check_bridge(data, clock):
    from piper_nero_teleop.nero_ctrl_node import NeroCtrlNode
    from piper_nero_teleop.student_receipt import DIRECT_MIT_PREFIX
    from sensor_msgs.msg import JointState
    import student_policy_bridge as bridge
    import student_right_bridge
    from student_feedback import Feedback
    from student_start_pose import StartPath

    state = Feedback([], [], 0., 0., True, clock.now)
    receipts = []
    receiver = SimpleNamespace(
        student_receipt_pub=SimpleNamespace(publish=receipts.append),
        follower_control_mode='mit_gravity', _check_can_control=lambda: True,
        arm_joint_names=student_right_bridge.JOINT_NAMES, gripper_follow_force_default=1.5,
        _state_lock=threading.Lock(), _command_lock=threading.Lock())

    def publish(target, stamp, fb, *, mode):
        assert mode == 'direct_mit'
        student_right_bridge.validate(target, stamp, fb, change_mode=True, timed=True, direct_mit=True)
        msg = JointState()
        msg.name = student_right_bridge.NAMES
        msg.position = list(map(float, target))
        msg.header.frame_id = DIRECT_MIT_PREFIX + str(len(receipts))
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(time.time_ns(), 10**9)
        receiver._latest_joint_stamp = time.time()
        receiver._current_joint_positions = fb.q
        NeroCtrlNode._joint_command_callback(receiver, msg)
        assert receipts and receipts[-1] is msg and not receiver._student_js_requested
        assert [*receiver._target_joint_positions, receiver._target_gripper_opening] == list(target)

    policy = bridge.PolicyJS(lambda: state, publish, StartPath(reserve_cube=False), lambda *a, **k: None)
    with patch.object(bridge, 'time', clock), patch.object(student_right_bridge, 'time', clock):
        for index, (qpos, target) in enumerate(zip(data['qpos'], data['target'])):
            state.q = qpos[-9:-2].tolist()
            state.width = float(np.clip(qpos[-2]-qpos[-1], 0., .1))
            state.qd = data['qd'][index].tolist()
            if index == 0:
                policy.enter('mit_sysid_121443_v5', control_hz=round(1/float(data['dt'])))
            clock.now += float(data['dt'])
            state.stamp = clock.now
            policy.target(dict(target=target, image_time=clock.now))
        with redirect_stderr(StringIO()):
            policy.hold('offline', keep_target=True)
    assert len(receipts) == len(data['target'])+2
    return dict(accepted=len(receipts)-2, status='MIT')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('side', choices=['bridge', 'inference'])
    parser.add_argument('traces', nargs='+', type=Path)
    parser.add_argument('--checkpoint', type=Path, help='离线推理使用的 MIT 权重')
    args = parser.parse_args()
    if args.checkpoint and args.side != 'inference':
        parser.error('--checkpoint 仅用于 inference')
    for path in args.traces:
        clock = SimpleNamespace(now=10.)
        clock.monotonic = lambda: clock.now
        with np.load(path) as saved:
            data = dict(saved)
        if float(data['dt']) not in (.01, .02):
            raise ValueError("轨迹需要 50 或 100 Hz")
        try:
            row = (check_bridge(data, clock) if args.side == 'bridge'
                   else check_inference(data, clock, args.checkpoint))
        except ValueError as error:
            row = dict(blocked=str(error), step=round((clock.now-10.)/float(data['dt'])))
        print(json.dumps(dict(trace=path.name, **row), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
