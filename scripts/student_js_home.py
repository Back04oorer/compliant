"""Seven-axis JS approach on the existing follower, followed by a measured MIT hold."""
from contextlib import nullcontext
import sys
import time

import numpy as np

from student_joint_limits import HOME_MAX_LEAD, J2_LOW, check_limits
from student_start_pose import CubeZoneClearanceError, SPEED, StartPath, stationary, stop_key

ARRIVAL = .02  # same encoder tolerance as dual_arm_lab's JS settle check, radians
TRAINING_WIDTH = .076
MAX_WIDTH = .100
WIDTH_SPEED = .020  # total opening, m/s


def check_home(state, goal, width):
    check_limits(state.q)
    if (not state.ready or not 0 <= time.monotonic()-state.stamp <= .15
            or max(abs(np.asarray(state.q)-goal)) > ARRIVAL
            or max(map(abs, state.qd)) > .06):
        raise ValueError("MIT 保持下七轴实测未稳定在训练起姿，不能启动 Student")
    if abs(state.width-width) > .004 + 1e-12:
        raise ValueError(f"MIT 保持下夹爪未到位：实测 {state.width*1000:.1f} mm，目标 {width*1000:.1f} mm")


def legal_seed(q):
    check_limits(q, j2_entry=True)
    seed = np.array(q, dtype=float)
    seed[1] = max(seed[1], J2_LOW)
    return seed


def check_sample_age(state, now):
    age = now - state.stamp
    if not 0 <= age <= .15:
        raise ValueError(f"JS 回位 CAN 反馈年龄 {age*1000:.0f} ms，要求 0–150 ms")


def mode_detail(state):
    label = "JS" if state.js_ready else "MIT" if state.ready else "未就绪"
    return f"{label} {getattr(state, 'mode_detail', '')}".strip()


def wait_for_js(read, stopped):
    # A single J-mode report during MIT -> JS does not establish a settled switch.
    # Hold the initial setpoint throughout the existing 300 ms transition window.
    deadline = time.monotonic() + .30
    previous_js_stamp = None
    saw_j_mode = False
    samples = []
    while not stopped():
        state = read()
        now = time.monotonic()
        check_sample_age(state, now)
        detail = mode_detail(state)
        if not samples or detail != samples[-1]:
            samples.append(detail)
        if now > deadline or not (state.ready or state.js_ready):
            raise ValueError("未确认 right follower 的 JS 模式反馈：" + " → ".join(samples))
        if state.js_ready:
            saw_j_mode |= getattr(state, "reported_motion", 1) == 1
            if saw_j_mode and previous_js_stamp is not None and state.stamp > previous_js_stamp:
                return True
            previous_js_stamp = state.stamp
        else:
            previous_js_stamp = None
            saw_j_mode = False
    return False


def stream_js(path, seed, width, read, send, stopped, report):
    delta = path.goal - seed
    length = float(max(abs(delta)))
    direction = delta / length if length else np.zeros(7)
    progress = 0.
    now = time.monotonic()
    then = last_motion = last_report = now
    best_error = length
    stable_since = None
    entered = False
    while not stopped():
        state = read()
        now = time.monotonic()
        dt, then = now-then, now
        check_sample_age(state, now)
        if not state.js_ready:
            raise ValueError(f"JS 回位中模式或使能发生变化：{mode_detail(state)}，"
                             f"周期 {dt*1000:.0f} ms，反馈年龄 {(now-state.stamp)*1000:.0f} ms")
        if dt > .30:
            raise ValueError(f"JS 回位控制周期间隔 {dt*1000:.0f} ms，超过 300 ms")
        q = np.asarray(state.q)
        entered = entered or q[1] >= J2_LOW
        check_limits(q, j2_entry=not entered)
        if max(map(abs, state.qd)) > .55 or abs(state.width-width) > .004:
            raise ValueError("JS 回位速度或夹爪保持异常")
        ref = seed + progress*direction
        if max(abs(ref-q)) > .024:
            raise ValueError("实测关节偏离已检查的 JS 路径")
        errors = abs(path.goal-q)
        axis = int(np.argmax(errors))
        err = errors[axis]
        if best_error-err >= np.deg2rad(.05):
            best_error, last_motion = err, now
        if now-last_report >= 1.:
            report(f"JS 七轴同步回位，最大误差 J{axis+1} {np.degrees(err):.2f}°")
            last_report = now
        if progress == length and err <= ARRIVAL and max(map(abs, state.qd)) <= .06:
            if stable_since is None:
                stable_since = now
            if now-stable_since >= .5:
                return state
        else:
            stable_since = None
        if now-last_motion > 4.:
            raise ValueError(f"JS 回位停滞，J{axis+1} 尚差 {np.degrees(err):.2f}°")
        step = min(length-progress, SPEED*dt, .008)
        moving = direction != 0
        if moving.any():
            room = HOME_MAX_LEAD - np.sign(direction[moving])*(ref-q)[moving]
            step = max(0., min(step, min(room/abs(direction[moving]))))
        target = ref + step*direction
        if max(abs(target-q)) <= HOME_MAX_LEAD + 1e-12:
            progress = min(length, progress+step)
        else:
            target = ref
        path.sweep(q, target, state.width, width)
        if stopped():
            break
        send([*target, width], state.stamp, state, mode="js")
    return None


def restore_width(path, seed, width, read, send, stopped, goal=TRAINING_WIDTH):
    then = last_motion = time.monotonic()
    best_error = abs(goal-width)
    ref = width
    while not stopped():
        state = read()
        now = time.monotonic()
        check_sample_age(state, now)
        if not state.js_ready or now-then > .30:
            raise ValueError("夹爪回位时 JS 模式或控制周期中断")
        q = np.asarray(state.q)
        check_limits(q, j2_entry=True)
        if max(abs(q-seed)) > .024 or max(map(abs, state.qd)) > .55:
            raise ValueError("夹爪回位时七轴保持异常")
        error = abs(goal-state.width)
        if best_error-error >= .0005:
            best_error, last_motion = error, now
        if now-last_motion > 3.:
            raise ValueError(f"夹爪回位停滞，目标 {goal*1000:.0f} mm，实测 {state.width*1000:.1f} mm")
        if abs(state.width-ref) > .004:
            raise ValueError("夹爪实测开度偏离回位路径")
        step = WIDTH_SPEED * (now-then)
        then = now
        ref += np.clip(goal-ref, -step, step)
        ref = float(np.clip(ref, state.width-.003, state.width+.003))
        path.sweep(q, seed, state.width, ref, releasing_fingers=True)
        if stopped():
            return False
        send([*seed, ref], state.stamp, state, mode="js")
        if abs(ref-goal) < 1e-9 and error <= .002 + 1e-12:
            return True
    return False


def check_return_path(path, state, seed, travel_width=TRAINING_WIDTH):
    path.sweep(np.asarray(state.q), seed, state.width, releasing_fingers=True)
    path.sweep(seed, seed, state.width, travel_width, releasing_fingers=True)
    n = path.sweep(seed, path.goal, travel_width)
    if travel_width != TRAINING_WIDTH:
        path.sweep(path.goal, path.goal, travel_width, TRAINING_WIDTH)
    return n


def home_workspace(policy):
    """Use the same reserved placement area for preflight, initial homing and R."""
    return {policy: True} if policy in ("wide", "centered") else {}


def prepare_start(read, connect, *, execute, confirmed=False, report=print, scene_path=None,
                  return_stop=None, wide=False, centered=False):
    # Only the in-window R command releases a possible load before moving.
    returning = return_stop is not None
    travel_width = MAX_WIDTH if returning else TRAINING_WIDTH
    scene = {} if scene_path is None else dict(scene_path=scene_path)
    if wide:
        scene["wide"] = True
    if centered:
        scene["centered"] = True
    path = StartPath(**scene)
    check_limits(path.goal, "训练起始目标")
    initial = read()
    stationary(initial, j2_entry=True)
    seed = legal_seed(initial.q)
    cleared_cube = False
    try:
        n = check_return_path(path, initial, seed, travel_width)
    except CubeZoneClearanceError as exc:
        if returning or not execute or not sys.stdin.isatty():
            raise
        # First establish whether an empty table actually resolves the block.
        # Keep this model local to the present operator-confirmed homing run.
        path = StartPath(reserve_cube=False, **scene)
        n = check_return_path(path, initial, seed)
        report(f"{exc}。移走方块后，当前张爪及回位路径通过桌面与自碰检查。")
        if input("如能安全移走黑块，请清空摆放区、确认空夹并将手撤离；"
                 "完成后输入 EMPTY，回车取消 > ").strip().upper() != "EMPTY":
            return False
        cleared_cube = True
    print("实测 J1–J7（度）", np.round(np.degrees(initial.q), 2), flush=True)
    print("目标 J1–J7（度）", np.round(np.degrees(path.goal), 2), flush=True)
    if not execute:
        print(f"只读回位检查通过，共 {n} 个姿态，当前开度 {initial.width*1000:.1f} mm。", flush=True)
        return
    if returning:
        report("R 原地张至 100 mm，七轴同步回位后恢复 76 mm，窗口按 S 停止。")
    else:
        print(f"M 将空夹爪从 {initial.width*1000:.1f} mm 调到 76 mm，再七轴同步回位。"
              f"路径检查 {n} 个姿态，速度设置 3%，到位切回 MIT。", flush=True)
        if not sys.stdin.isatty():
            raise ValueError("请在交互终端运行")
        if (cleared_cube or not confirmed) and input("确认空夹、路径清空。输入 M 开始，运动中按 S 停止 > ").strip().upper() != "M":
            return False
    send = connect()
    state = read()
    stationary(state, j2_entry=True)
    if max(abs(np.asarray(state.q)-initial.q)) > .01 or abs(state.width-initial.width) > .002:
        raise ValueError("确认后起点已变化，请重新规划")
    seed = legal_seed(state.q)
    width = state.width
    check_return_path(path, state, seed, travel_width)
    state = read()
    stationary(state, j2_entry=True)
    if not state.ready or max(abs(np.asarray(state.q)-seed)) > HOME_MAX_LEAD or abs(state.width-width) > .002:
        raise ValueError("JS 切换前起点或模式已变化")
    path.sweep(np.asarray(state.q), seed, state.width, releasing_fingers=True)
    width = state.width
    with nullcontext(return_stop) if returning else stop_key() as stopped:
        if stopped():
            return False
        arrived = False
        try:
            send([*seed, width], state.stamp, state, mode="js")
            if not wait_for_js(read, stopped):
                return False
            if (not returning and width == travel_width) or restore_width(
                    path, seed, width, read, send, stopped, travel_width):
                at_goal = stream_js(path, seed, travel_width, read, send, stopped, report)
                if at_goal is not None:
                    arrived = not returning or restore_width(path, path.goal, at_goal.width, read, send, stopped)
        finally:
            # On any exit cancel the interpolation. The driver also expires JS
            # independently if this process, its mux route or feedback is lost.
            state = read()
            lost_arrival = arrived and (
                not state.js_ready or max(abs(np.asarray(state.q)-path.goal)) > ARRIVAL
                or max(map(abs, state.qd)) > .06 or abs(state.width-TRAINING_WIDTH) > .004)
            if lost_arrival:
                arrived = False
            target = path.goal if arrived else legal_seed(state.q)
            width = TRAINING_WIDTH if arrived else state.width
            path.sweep(np.asarray(state.q), target, state.width, width, releasing_fingers=not arrived)
            send([*target, width], state.stamp, state, mode="mit")
            deadline = time.monotonic()+1.
            while True:
                state = read()
                if state.ready:
                    break
                if not state.js_ready or time.monotonic() >= deadline:
                    raise ValueError("未确认 right follower 切回 MIT")
            if lost_arrival:
                raise ValueError("切换前 JS 到位反馈已变化，已在当前位置切回 MIT")
        if not arrived:
            report("JS 回位已暂停，已切回 MIT 保持。")
            return False
        since = time.monotonic()
        while True:
            if stopped():
                return False
            check_home(state, path.goal, width)
            if time.monotonic()-since >= .5:
                break
            state = read()
    report("七轴实测到位，已确认 MIT 保持稳定。")
    if cleared_cube:
        report("现在可以把黑块放回黄框，手撤离后再确认 RUN。")
    return True
