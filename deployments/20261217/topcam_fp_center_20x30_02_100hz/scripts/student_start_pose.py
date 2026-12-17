"""Low-speed, feedback-paced approach to the training joint configuration."""
from contextlib import contextmanager
from itertools import combinations
import math
import os
from pathlib import Path
import select
import sys
import termios
import time
import tty
import xml.etree.ElementTree as ET

import coal
import numpy as np
import pinocchio as pin

from student_joint_limits import (
    HOME_MAX_LEAD, J2_NEAR_LIMIT, J2_LOW, J2_MAX_LEAD, J2_RECOVERED, J2_SLEW,
    MIT_POSITION_QUANTUM, WRIST_HOME_LEAD, WRIST_HOME_SPEED, check_limits,
)

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "sim/assets"
SCENE = ROOT / "sim/piper_fast_grasp/d435_right_cube.xml"
TOPCAM_SCENE = SCENE.with_name("d435_right_20261214.xml")
SPEED = .12             # maximum joint reference speed, rad/s
PATH_SPACING = .005    # maximum spacing in any joint in the collision sweep, rad
ARRIVAL = .035          # measured per-joint tolerance, rad


def training_goal(scene_path=SCENE):
    return np.fromstring(ET.parse(scene_path).find(".//numeric[@name='home_joints']").get("data"), sep=" ")


class CubeZoneClearanceError(ValueError):
    """A homing sample overlaps the reserved placement area or its margin."""


class StartPath:
    def __init__(self, *, reserve_cube=True, scene_path=SCENE, wide=False, centered=False):
        scene = ET.parse(scene_path)
        self.goal = training_goal(scene_path)
        urdf = str(ASSETS / "agx_arm_description/nero_with_gripper.urdf")
        self.model = pin.buildModelFromUrdf(urdf)
        self.geometry = pin.buildGeomFromUrdf(self.model, urdf, pin.GeometryType.COLLISION,
                                              package_dirs=[str(ASSETS)])
        self.data = self.model.createData()
        self.placements = self.geometry.createData()
        names = [f"joint{i}" for i in range(1, 8)] + ["gripper", "gripper_joint1", "gripper_joint2"]
        self.indices = [self.model.joints[self.model.getJointId(n)].idx_q for n in names]
        self.q = pin.neutral(self.model)
        links = self.geometry.geometryObjects
        self.shapes = [g.geometry for g in links]
        self.names = [g.name for g in links]
        fingers = {self.model.getJointId(n) for n in ("gripper_joint1", "gripper_joint2")}
        self.finger_geoms = {i for i, g in enumerate(links) if g.parentJoint in fingers}
        self.pairs = []
        for i, j in combinations(range(len(links)), 2):
            a, b = links[i].parentJoint, links[j].parentJoint
            if a != b and self.model.parents[a] != b and self.model.parents[b] != a:
                self.pairs.append((i, j, .001))
        self.fixed = []
        table = scene.find(".//geom[@name='grasp_table']")
        center = np.fromstring(table.get("pos"), sep=" ")
        size = 2 * np.fromstring(table.get("size"), sep=" ")
        self.add_obstacle("桌面", center, size)
        # Enclose the complete yellow placement box plus a 40 mm cube at any yaw.
        box = np.fromstring(scene.find(".//body[@name='box']").get("pos"), sep=" ")
        if reserve_cube:
            # A 40 mm square spans at most 56.6 mm at arbitrary yaw.
            if centered:
                from sim.piper_fast_grasp.topcam_workspace import CENTERED_SPAN, TOPCAM_TABLE_CENTER
                xy = TOPCAM_TABLE_CENTER
                span = np.asarray(CENTERED_SPAN) + .060
            else:
                xy = box[:2]
                span = [.36, .36] if wide else [.20, .20]
            self.add_obstacle("方块摆放区", [*xy, center[2]+size[2]/2+.03], [*span, .06])
        self.request = coal.CollisionRequest()
        self.result = coal.CollisionResult()

    def add_obstacle(self, name, center, size):
        self.pairs.extend((i, len(self.shapes), .01)
                          for i, g in enumerate(self.geometry.geometryObjects) if g.parentJoint)
        self.names.append(name)
        self.shapes.append(coal.Box(*size))
        self.fixed.append(coal.Transform3s(np.eye(3), np.asarray(center)))

    def check(self, joints, width, *, releasing_fingers=False):
        request = self.request
        self.q[self.indices] = np.r_[joints, width, width/2, -width/2]
        pin.updateGeometryPlacements(self.model, self.data, self.geometry, self.placements, self.q)
        poses = [coal.Transform3s(x.rotation, x.translation) for x in self.placements.oMg] + self.fixed
        for i, j, margin in self.pairs:
            # A closed empty gripper starts with its opposing finger faces touching.
            if releasing_fingers and width <= .002 and {i, j} == self.finger_geoms:
                continue
            request.security_margin = margin
            self.result.clear()
            if coal.collide(self.shapes[i], poses[i], self.shapes[j], poses[j], request, self.result):
                message = f"路径间隙不足：{self.names[i]} / {self.names[j]}"
                if self.names[j] == "方块摆放区":
                    raise CubeZoneClearanceError(message)
                raise ValueError(message)

    def sweep(self, start, end, width, end_width=None, *, releasing_fingers=False):
        end_width = width if end_width is None else end_width
        delta = end - start
        count = max(1, math.ceil(max(abs(delta))/PATH_SPACING), math.ceil(abs(end_width-width)/.002))
        for fraction in np.linspace(0., 1., count+1):
            self.check(start + fraction*delta, width + fraction*(end_width-width),
                       releasing_fingers=releasing_fingers and end_width >= width)
        return count+1


def stationary(state, *, j2_entry=False):
    check_limits(state.q, j2_entry=j2_entry)
    if max(map(abs, state.qd)) > .1:
        raise ValueError("请等右臂停稳后重新规划")


@contextmanager
def stop_key():
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd, termios.TCSANOW)
        def stopped():
            if not select.select([fd], [], [], 0)[0]:
                return False
            return os.read(fd, 1).lower() in (b"s", b"q", b"\x1b", b"")
        yield stopped
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def follow(path, start, width, read, publish, stopped, report=print, *, wrist_goal=None, hold_wrist=False):
    goal = path.goal if wrist_goal is None else wrist_goal
    delta = goal-start
    length = max(abs(delta))
    direction = delta / length if length else np.zeros_like(delta)
    moving = direction != 0
    lead = np.full(7, HOME_MAX_LEAD)
    tracking = np.full(7, .024)
    if wrist_goal is not None or hold_wrist:
        lead[5] = tracking[5] = WRIST_HOME_LEAD
    speed = SPEED if wrist_goal is None else WRIST_HOME_SPEED
    wrist_peak = start[5]
    progress = 0.
    then = last_motion = last_report = time.monotonic()
    measured_error = length
    stable = None
    first_target = True
    while True:
        if stopped():
            return False
        state = read()
        now = time.monotonic()
        dt, then = now-then, now
        if dt > .45 or not 0 <= now-state.stamp <= .15:
            raise ValueError("控制周期中断或 CAN 反馈过期")
        q = np.asarray(state.q)
        if not state.ready or max(map(abs, state.qd)) > .55 or abs(state.width-width) > .004:
            raise ValueError("MIT、关节速度或夹爪保持反馈异常")
        if wrist_goal is not None:
            sign = direction[5]
            if sign*(wrist_peak-q[5]) > math.radians(.3) or abs(state.qd[5]) > .15:
                raise ValueError("J6 单轴移动期间方向或速度异常")
            if sign*(q[5]-wrist_peak) > 0:
                wrist_peak = q[5]
        goal_error = abs(goal-q)
        worst = int(np.argmax(goal_error))
        err = goal_error[worst]
        if measured_error - err >= math.radians(.05):
            last_motion, measured_error = now, err
        if now-last_report >= 1.:
            if wrist_goal is not None:
                echo = getattr(state, "j6_mit_target", None)
                current = getattr(state, "j6_current_abs_a", None)
                echo_text = "未采到" if echo is None else f"{np.degrees(echo):.3f}°"
                current_text = "未采到" if current is None else f"{current:.3f} A"
                report(f"J6 实测 {np.degrees(q[5]):.3f}°，最近目标 "
                       f"{np.degrees(start[5]+progress*direction[5]):.3f}°，CAN 回显 {echo_text}，"
                       f"电机电流幅值 {current_text}，训练目标 {np.degrees(goal[5]):.3f}°")
            else:
                report(f"距起始姿态最大关节误差 J{worst+1} {np.degrees(err):.1f}°")
            last_report = now
        # Keep every new setpoint on the prechecked line, even when one joint lags.
        ref = start + progress*direction
        if np.any(abs(ref-q) > tracking + 1e-12):
            raise ValueError("关节偏离已检查的路径")
        if (err <= ARRIVAL and max(map(abs, state.qd)) <= .06
                and (wrist_goal is None or (progress >= length and
                     abs(q[5]-start[5]) >= math.radians(.3)))):
            stable = now if stable is None else stable
            if now-stable >= .5:
                return True
        else:
            stable = None
        step = min(length-progress, .008, speed*dt)
        candidate = ref + step*direction
        if np.any(abs(candidate-q) > lead) and moving.any():
            # Scale the common path step to the first joint's tracking boundary.
            # A compliant wrist may leave less room than one nominal time step.
            room = lead[moving] - np.sign(direction[moving])*(ref-q)[moving]
            step = max(0., min(step, np.min(room / abs(direction[moving]))))
        target = ref + step*direction
        if np.all(abs(target-q) <= lead + 1e-12):
            progress = min(length, progress + step)
        else:
            target = ref  # A joint has drifted outside the margin. Hold for feedback.
        if now-last_motion > 4.:
            axis = int(np.argmax(abs(candidate-q)))
            raise ValueError(f"右臂未能跟上目标，4 秒内实测最大到位误差未减少 0.05°。"
                             f"下一步跟踪误差最大为 J{axis+1}，实测 {np.degrees(q[axis]):.3f}°，"
                             f"当前目标 {np.degrees(ref[axis]):.3f}°，"
                             f"距训练姿态最远为 J{worst+1}（{np.degrees(err):.1f}°）。请检查负载或阻挡")
        path.sweep(q, target, state.width, width)
        if stopped():
            return False
        publish([*target, width], state.stamp, state)
        if first_target:
            report("已发送 J6 单轴首个目标，其余轴目标固定。" if wrist_goal is not None else
                   f"已发送整臂慢速段首个目标，当前距训练起始姿态最大关节误差 {np.degrees(err):.1f}°。")
            first_target = False


def recovery_waypoint(state, *, was_outside=False):
    # An already-running follower needs the separate recovery only after a
    # measured violation. Retain it if the position just crossed back during M.
    if state.q[1] >= J2_LOW and not (was_outside and state.q[1] <= J2_LOW + J2_NEAR_LIMIT):
        return None
    waypoint = np.array(state.q, dtype=float)
    waypoint[1] = J2_RECOVERED
    check_limits(waypoint, "J2 回正目标")
    return waypoint


def wrist_waypoint(start, goal):
    if abs(start[5]-goal[5]) <= ARRIVAL:
        return None
    wrist = start.copy()
    wrist[5] = goal[5]
    return wrist


def check_start_path(path, state, waypoint):
    start = np.asarray(state.q)
    count = 1
    wrist = wrist_waypoint(waypoint if waypoint is not None else start, path.goal)
    for end in (waypoint, wrist, path.goal):
        if end is not None:
            count += path.sweep(start, end, state.width) - 1
            start = end
    return count


def recover_j2(path, origin, waypoint, read, publish, stopped, report=print):
    reference = max(J2_LOW, origin.q[1])
    peak = origin.q[1]
    started = previous = time.monotonic()
    last_report = started - 1
    last_sent = None
    sent = 0
    missing_echo_since = None
    stalled_since = None
    stalled_angle = origin.q[1]
    reported_extension = False
    stable = None
    print("J2 正在低速回正，按 S 停止。", flush=True)
    extended = False
    try:
        while not stopped():
            state = read()
            now = time.monotonic()
            dt, previous = now - previous, now
            if dt > .45 or not 0 <= now-state.stamp <= .15:
                raise ValueError("J2 回正期间 CAN 反馈或控制周期超时")
            wire = getattr(state, "j2_mit_target", None)
            if now - last_report >= 1 or now - started > 10:
                wire_text = "本次采样未见" if wire is None else f"{math.degrees(wire):.3f}°"
                sent_text = "尚未发布" if last_sent is None else f"{math.degrees(last_sent):.3f}°"
                detail = (f"J2 实测 {math.degrees(state.q[1]):.3f}°，"
                          f"ROS 最近目标 {sent_text}（已发布 {sent} 次），本机 CAN 发送回显 {wire_text}")
                if now - started > 10:
                    raise ValueError(f"J2 回正超时，未进入起始姿态移动阶段。{detail}")
                report(detail)
                last_report = now
            check_limits(state.q, j2_entry=True)
            angle = state.q[1]
            if (not state.ready or max(map(abs, state.qd)) > .1
                    or abs(state.qd[1]) > math.radians(2)
                    or abs(state.width-origin.width) > .004
                    or max(abs(state.q[i]-origin.q[i]) for i in (0, 2, 3, 4, 5, 6)) > .024):
                raise ValueError("J2 回正期间 MIT、速度或保持位置反馈异常")
            if angle < peak-math.radians(.05) or angle > J2_RECOVERED+math.radians(.15):
                raise ValueError("J2 回正方向或跟踪误差异常")
            peak = max(peak, angle)
            q = np.asarray(state.q)
            path.check(q, state.width)
            # A compliant follower can settle short of the waypoint. The next sweep
            # is planned from measured joints, so hand over once safely inside.
            near_waypoint = abs(angle - J2_RECOVERED) <= math.radians(.15)
            settled_speed = math.radians(.5 if near_waypoint else .1)
            at_reference_limit = last_sent is not None and (
                last_sent >= min(J2_RECOVERED, angle + J2_MAX_LEAD) - math.radians(.001))
            if (at_reference_limit and angle >= J2_LOW + J2_NEAR_LIMIT
                    and max(map(abs, state.qd)) <= settled_speed):
                stable = now if stable is None else stable
                if now-stable >= .5:
                    extended = False
                    return state
            else:
                stable = None
            # The first legal command is the boundary. Slew the reference inward from
            # there; never issue an out-of-range setpoint even to match the encoder.
            ahead = min(J2_RECOVERED, reference + J2_SLEW * dt)
            lead = J2_MAX_LEAD
            if ahead > angle + lead:
                # Verify the preceding position actually appeared in the follower's
                # TX frames before allowing the existing normal-homing lead.
                echoed = (last_sent is not None and wire is not None
                          and abs(wire - last_sent) <= MIT_POSITION_QUANTUM + 1e-9)
                if echoed:
                    lead = HOME_MAX_LEAD
                    missing_echo_since = None
                    if not reported_extension:
                        report(f"已核对 J2 发送回显，继续以 0.4°/秒向内推进，"
                               f"目标最多领先实测 {math.degrees(lead):.2f}°。")
                        reported_extension = True
                elif last_sent is not None:
                    if missing_echo_since is None:
                        missing_echo_since = now
                    if now - missing_echo_since > .5:
                        raise ValueError("J2 回正未取得匹配的 CAN 发送回显，停止推进")
            else:
                missing_echo_since = None
            if (lead == HOME_MAX_LEAD and angle < J2_LOW + J2_NEAR_LIMIT
                    and last_sent >= min(J2_RECOVERED, angle + lead) - MIT_POSITION_QUANTUM):
                if stalled_since is None or angle - stalled_angle >= math.radians(.05):
                    stalled_since, stalled_angle = now, angle
                elif now - stalled_since >= 2.:
                    raise ValueError(f"J2 发送回显 {math.degrees(wire):.3f}°，实测 {math.degrees(angle):.3f}°，"
                                     "达到跟踪上限后连续两秒未见有效回正，停止移动")
            else:
                stalled_since = None
            reference = max(reference, min(ahead, angle + lead))
            if reference < angle or reference > angle + lead:
                continue  # Hold the last target until the measured position catches up.
            target = waypoint.copy()
            target[1] = reference
            path.sweep(q, target, state.width, origin.width)
            if stopped():
                break
            publish([*target, origin.width], state.stamp, state, recovery_origin=origin)
            extended = reference > angle + J2_MAX_LEAD
            last_sent = reference
            sent += 1
    finally:
        if extended:
            # The shared follower keeps its last setpoint after mux release.
            # On a stop, unload the extra tracking error using fresh feedback.
            try:
                hold = read()
                stationary(hold, j2_entry=True)
                if not hold.ready or not 0 <= time.monotonic() - hold.stamp <= .15:
                    raise ValueError("保持反馈无效")
                target = waypoint.copy()
                target[1] = max(J2_LOW, hold.q[1])
                path.sweep(np.asarray(hold.q), target, hold.width, origin.width)
                publish([*target, origin.width], hold.stamp, hold, recovery_origin=origin)
                report("J2 回正中止，已发布当前位置的限位内保持目标。")
            except (ValueError, OSError, RuntimeError) as exc:
                report(f"J2 回正中止，保持指令未确认：{exc}")
    return None


def prepare_start(read, connect, *, execute, confirmed=False, report=print):
    path = StartPath()
    state = read()
    stationary(state, j2_entry=True)
    start, width = np.asarray(state.q), state.width
    check_limits(path.goal, "训练起始目标")
    waypoint = recovery_waypoint(state)
    count = check_start_path(path, state, waypoint)
    if waypoint is not None:
        print(f"先单独回正 J2：{np.degrees(start[1]):.3f}° → {np.degrees(J2_RECOVERED):.3f}°，"
              "其余关节和夹爪保持。", flush=True)
    if wrist_waypoint(start, path.goal) is not None:
        print(f"整臂移动前先单独对齐 J6 至 {np.degrees(path.goal[5]):.2f}°，"
              "空夹、确认腕部及线缆有间隙。J6 目标速度上限 1.5°/秒，最多领先实测 3°。", flush=True)
    print("实测 J1–J7（度）", np.round(np.degrees(start),1), flush=True)
    print("目标 J1–J7（度）", np.round(np.degrees(path.goal),1), flush=True)
    travel = abs(path.goal - (waypoint if waypoint is not None else start))
    largest = int(np.argmax(travel))
    print(f"到训练起姿的慢速段：J{largest+1} 行程最大，"
          f"共 {np.degrees(travel[largest]):.1f}°，指令速度上限 {np.degrees(SPEED):.1f}°/秒。", flush=True)
    print(f"起始路径检查通过，共 {count} 个采样姿态。夹爪保持 {width*1000:.1f} mm。", flush=True)
    if not execute:
        return
    if not sys.stdin.isatty():
        raise ValueError("请在交互终端运行")
    print("确认夹爪空载、另一只臂和周围物体已让开。运动中按 S 暂停。", flush=True)
    if not confirmed and input("输入 M 开始移动，回车返回 > ").strip().upper() != "M":
        return False
    publish = connect()
    current = read()
    stationary(current, j2_entry=True)
    if max(abs(current.q-start)) > .01 or abs(current.width-width) > .002:
        raise ValueError("确认后起点已变化，请重新规划")
    waypoint = recovery_waypoint(current, was_outside=start[1] < J2_LOW)
    check_start_path(path, current, waypoint)
    with stop_key() as stopped:
        if waypoint is not None:
            recovered = recover_j2(path, current, waypoint, read, publish, stopped, report)
            if recovered is None:
                print("J2 回正已暂停。", flush=True)
                return False
            report(f"J2 实测 {np.degrees(recovered.q[1]):.3f}°，已在限位内稳定，开始复核到训练起始姿态的路径。")
            current = recovered
        stationary(current)
        start = np.asarray(current.q)
        if waypoint is not None:
            before_sweep = time.monotonic()
            samples = check_start_path(path, current, None)
            report(f"整臂路径复核通过，检查 {samples} 个姿态，耗时 {(time.monotonic()-before_sweep)*1000:.0f} ms。")
        wrist = wrist_waypoint(start, path.goal)
        if wrist is None:
            arrived = follow(path, start, current.width, read, publish, stopped, report)
        else:
            arrived = align_wrist_and_follow(path, start, wrist, current.width, read, publish, stopped, report)
    report("右臂已在训练起始姿态稳定到位。" if arrived else "已暂停移动。")
    return arrived


def align_wrist_and_follow(path, start, wrist, width, read, publish, stopped, report):
    last_target = None
    arrived = False

    def send(target, stamp, state):
        nonlocal last_target
        if abs(target[5]-state.q[5]) > HOME_MAX_LEAD:
            echo = getattr(state, "j6_mit_target", None)
            if last_target is None or echo is None or not abs(echo-last_target[5]) <= MIT_POSITION_QUANTUM + 1e-9:
                raise ValueError("J6 上一条目标没有匹配的 CAN 回显，停止移动")
        publish(target, stamp, state, wrist_home=True)
        last_target = target

    try:
        if not follow(path, start, width, read, send, stopped, report, wrist_goal=wrist):
            return False
        state = read()
        stationary(state)
        if (not state.ready or abs(state.width-width) > .004 or abs(state.q[5]-wrist[5]) > ARRIVAL
                or state.j6_mit_target is None or abs(state.j6_mit_target-wrist[5]) > MIT_POSITION_QUANTUM):
            raise ValueError("J6 对齐后的姿态或夹爪反馈异常")
        # Retain the verified wrist setpoint across the handoff to keep the MIT preload.
        start = np.array(state.q)
        start[5] = wrist[5]
        path.sweep(np.asarray(state.q), start, state.width, width)
        path.sweep(start, path.goal, width)
        report(f"J6 单轴对齐通过，实测 {np.degrees(state.q[5]):.3f}°。开始整臂慢速段。")
        arrived = follow(path, start, width, read, send, stopped, report, hold_wrist=True)
        return arrived
    finally:
        if last_target is not None and not arrived:
            try:
                state = read()
                check_limits(state.q)
                hold = list(last_target)
                hold[5] = state.q[5]
                path.sweep(np.asarray(state.q), np.asarray(hold[:7]), state.width, width)
                publish(hold, state.stamp, state)
                echo = read().j6_mit_target
                if echo is None or abs(echo-hold[5]) > MIT_POSITION_QUANTUM:
                    raise ValueError("未取得 J6 保持指令的 CAN 回显")
                report("已用新鲜反馈卸掉 J6 的位置偏差，CAN 已回显保持目标。")
            except (RuntimeError, ValueError, OSError) as exc:
                report(f"中止后 J6 保持目标未确认：{exc}")
