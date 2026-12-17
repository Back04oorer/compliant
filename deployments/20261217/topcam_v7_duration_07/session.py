"""V7 on Legion. Offline physics, recorded observations and a first-action preview."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from sim.piper_fast_grasp import residual_eval as ev
from sim.piper_fast_grasp import topcam_deploy as tc


POLICY = Path('outputs/pose_student/compliant_duration_07/train/soft_012.pt')
POLICY_SHA = 'dbc7c9fb1dad92b4659cd9286c6a4f248d7a080c45e0afd339516e32270ad29c'


def controller():
    if mujoco.__version__ != '4.1.0':
        raise ValueError('V7 的物理回放需要训练时的 MuJoCo 4.1.0')
    tc.require_digest(POLICY, POLICY_SHA)
    tc.require_digest(ev.BASE, tc.CANDIDATES['centered'][1])
    ev.initialize()
    ctrl = ev.make_controller(POLICY, None, False, fine=True, wrist_reserve=True)
    if not (ctrl.sustain and ctrl.axes == 3 and ctrl.actor.centered and ctrl.control_hz == 100):
        raise ValueError('V7 模型或工作区不匹配')
    print(f'V7  {POLICY_SHA[:12]}  ·  MuJoCo {mujoco.__version__}  ·  MIT 100 Hz  ·  仅仿真与只读')
    return ctrl


def check_camera_model(ctrl):
    # This imports the same RealSense, tracker and feedback modules as the preview.
    # It neither opens a stream nor constructs any live drivers.
    from sim.piper_fast_grasp import student_right as live
    base, prior, camera = tc.load('centered', live.DEFAULT_MESH)
    if base.resolve() != ev.BASE.resolve():
        raise ValueError('TopCam 与 V7 必须使用同一居中版权重')
    e = ctrl.env
    state = SimpleNamespace(q=e.start_joints, qd=np.zeros(7), width=.076, stamp=1.)
    pose = np.r_[camera.area.center, 1., 0., 0., 0.]
    predicted = ctrl.predict(state, pose)
    for item, nominal in zip(predicted, prior.predict(state, pose), strict=True):
        np.testing.assert_allclose(item, nominal, atol=2e-6, rtol=0)
    ctrl.check(state, pose, predicted[1], predicted[2], camera.area, None)
    print(f'已核对相机模型、权重、工作区与起姿首步，中心 {camera.area.center} m。')
    ctrl.progress = None
    return live, (base, ctrl, camera)


def preview(ctrl):
    live, bundle = check_camera_model(ctrl)
    print('V7 只读预览，显示当前方块位姿与首步预测。未发送控制指令，不从未执行的指令估力。Q 退出。')
    view = tc.Window()
    view.run('NERO V7 | PREVIEW ONLY', lambda: live.run(topcam=bundle, window=view, after_homing=False))


def simulation(ctrl):
    for seed in (336015, 336002):
        cases = ['clean'] + ['touch'+str(n) for n in (2, 5, 10, 14, 18, 20)]
        rows = ev.episodes(ctrl, seed, cases, duration=200)
        for row in rows:
            case = row['case']
            ok = row['success']
            if case != 'clean':
                ok = (ok and row['applied_ticks'] == 200 and row.get('active_to_release')
                      and row.get('local_return_s') is not None and row.get('local_yield_mm', 0.) > 12.
                      and row.get('release_to_grasp_s') is not None)
            print(seed, case, '通过' if ok else '未通过', '施力步数', row['applied_ticks'],
                  '沿力位移 mm', round(row.get('local_yield_mm', 0.), 1),
                  '撤力后回位 s', row.get('local_return_s'), '夹住 s', round(row.get('grasp') or 0., 3),
                  row.get('error', ''))
            if not ok:
                raise ValueError('V7 离线回归未通过，请检查记录')
    print('V7 离线仿真通过。采用仿真方块位姿，未连接真机或相机。')


def study(ctrl, group, bridge):
    ctrl.progress = None
    valid = active = count = 0
    last = None
    for row in group[:95]:
        if bridge:
            q, v, width, stamp = row['q'], row['qd'], row['width'], row['joint_time']
        else:
            q, v, width, stamp = row['q_in'], row['qd_in'], row['width_in'], row['feedback_time']
        if stamp is None:
            return None
        if last is not None and abs(stamp-last-.01) < .001:
            valid += 1
        last = stamp
        count += 1
        state = SimpleNamespace(q=q, qd=v, width=width, stamp=stamp)
        ctrl.predict(state, np.array(row['pose']))
        ctrl.accept()
        # Teacher forcing. Do not compare the next observation against a hypothetical command.
        q0, v0, goal = ctrl.last
        ctrl.last = q0, v0, goal.new_tensor([row['target'][:7]])
        active += int(ctrl.in_window and ctrl.options[-1])
    return valid, max(0, count-1), active


def replay(ctrl, path):
    groups = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row['event'] == 'start':
            groups.append([])
        elif row['event'] == 'tick':
            groups[-1].append(row)
    groups = [g for g in groups if len(g) > 1]
    if not groups:
        raise ValueError('未找到可回放的已完成 TopCam MIT 记录')
    print('只读历史记录，每回合取前 95 个已接收目标，使用实际已发指令。')
    for bridge, name in [(False, '控制器输入 · 整包时标'), (True, '桥接端复采样 · 关节时标')]:
        values = [v for g in groups if (v := study(ctrl, g, bridge)) is not None]
        if not values:
            print(name, '无对应时标')
            continue
        print(name, '符合 10±1 ms 的间隔', sum(x[0] for x in values), '/', sum(x[1] for x in values),
              '触发过让位的回合', sum(x[2] > 0 for x in values), '/', len(values))
    print('回放只用于诊断采样和触发，不代表闭环成功率。V7 没有向电机发指令。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('offline', 'check', 'preview', 'logs'))
    parser.add_argument('record', type=Path, nargs='?')
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = controller()
    if args.mode == 'preview':
        preview(model)
    elif args.mode == 'logs':
        if args.record is None:
            parser.error('缺少离线记录')
        replay(model, args.record)
    else:
        check_camera_model(model)
        if args.mode == 'offline':
            simulation(model)
