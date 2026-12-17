"""NERO joint bounds shared by Student homing and its ROS command bridge."""
import math
import time

from pyAgxArm.api.constants import ROBOT_JOINT_LIMIT_PRESET_RAD

JOINT_NAMES = [f"joint{i}" for i in range(1, 8)]
J2_LOW = ROBOT_JOINT_LIMIT_PRESET_RAD["nero"]["joint2"][0]
J2_NEAR_LIMIT = math.radians(.20)
J2_RECOVERED = J2_LOW + math.radians(1.)
J2_MAX_LEAD = math.radians(.6)  # entry and initial, unconfirmed tracking range
HOME_MAX_LEAD = .020            # existing feedback-relative homing limit, rad
WRIST_HOME_LEAD = math.radians(3)  # J6 only, at follower Kp=5: at most 0.262 Nm proportional term
WRIST_HOME_SPEED = math.radians(1.5)
MIT_POSITION_QUANTUM = 25. / 65535  # V112 MIT position encoding, rad
J2_SLEW = math.radians(.4)
J4_HIGH = ROBOT_JOINT_LIMIT_PRESET_RAD["nero"]["joint4"][1]
J4_ENTRY_MAX = math.radians(.40)
J4_ENTRY_TARGET = J4_HIGH - math.radians(.20)  # at most 0.60 degrees inward
J4_NEAR = J4_HIGH - MIT_POSITION_QUANTUM


def check_limits(q, source="实测", *, j2_entry=False, j4_entry=False):
    if len(q) != 7 or not all(map(math.isfinite, q)):
        raise ValueError(f"右从臂{source}关节角无效，需要 7 个有限值")
    limits = ROBOT_JOINT_LIMIT_PRESET_RAD["nero"]
    violations = []
    for index, (name, angle) in enumerate(zip(JOINT_NAMES, q), 1):
        low, high = limits[name]
        if j4_entry and index == 4 and high < angle <= high + J4_ENTRY_MAX:
            continue
        if j2_entry and index == 2 and angle < low:
            if angle >= low - J2_MAX_LEAD:
                continue
            violations.append(
                f"J2 实测 {math.degrees(angle):.3f}°，首次使能 MIT 时位置目标会被截到 "
                f"{math.degrees(low):.3f}°，与反馈相差 {math.degrees(low-angle):.3f}°"
                f"（回正单步最大 {math.degrees(J2_MAX_LEAD):.2f}°）"
            )
            continue
        if angle < low or angle > high:
            direction, excess = ("低于下限", low-angle) if angle < low else ("高于上限", angle-high)
            violations.append(f"J{index} {source} {math.degrees(angle):.3f}°，"
                              f"范围 [{math.degrees(low):.3f}°, {math.degrees(high):.3f}°]，"
                              f"{direction} {math.degrees(excess):.3f}°")
    if violations:
        raise ValueError("超出 NERO 驱动限位：" + "；".join(violations))


def m_entry_seed(state):
    """Compute the only permitted first JS target from a stationary MIT snapshot."""
    seed = list(state.q)
    if len(seed) == 7 and J4_NEAR <= seed[3] <= J4_HIGH + J4_ENTRY_MAX:
        if (not state.ready or not 0 <= time.monotonic() - state.stamp <= .15
                or len(state.qd) != 7 or not all(math.isfinite(v) and abs(v) <= .1 for v in state.qd)
                or not 0 <= state.width <= .1):
            raise ValueError("J4 起点修正需要新鲜、静止的 MIT 反馈和有效夹爪开度")
        seed[3] = J4_ENTRY_TARGET
    check_limits(seed, j2_entry=True)
    seed[1] = max(seed[1], J2_LOW)
    check_limits(seed, "M 首条目标")
    return seed
