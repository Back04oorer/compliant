"""ROS Jazzy side of the local Student command pipe. It never selects a mux input."""
import json
import math
import os
import sys
import time
from uuid import uuid4

import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from piper_nero_teleop.student_receipt import COMMAND_PREFIX, JS_PREFIX, JS_PROBE_PREFIX, MIT_HOLD_PREFIX, RECEIPT_TOPIC

from piper_nero_teleop.student_receipt import TIMED_ARM_GAP, TIMED_WIDTH_GAP, TIMED_JS_PREFIX, TIMED_HOLD_PREFIX, TIMED_PROBE_PREFIX

from student_joint_limits import (
    HOME_MAX_LEAD, JOINT_NAMES, J2_LOW, J2_RECOVERED, J2_MAX_LEAD, J2_SLEW,
    MIT_POSITION_QUANTUM, WRIST_HOME_LEAD, WRIST_HOME_SPEED, check_limits, J4_HIGH, J4_NEAR, m_entry_seed,
)

from can_by_serial import resolve_can
from right_pair import local_controllers
from student_feedback import LiveFeedback, snapshot
from sim.piper_fast_grasp.student_trial import MAX_POSE_AGE

NS = "/slave_right"
CMD = NS + "/vla_joint_cmd"
MUX = NS + "/joint_cmd_mux"
NAMES = JOINT_NAMES + ["gripper"]
GRAVITY_TOPIC = NS + "/joint_states_compensated"


def validate(target, observed_at, feedback, *, recovery_origin=None, wrist_home=False, change_mode=False,
             timed=False, direct_mit=False, m_entry=False, previous_j4=None):
    now = time.monotonic()
    if not 0 <= now - observed_at <= .40:
        raise ValueError(f"指令观测时间戳超出范围（{(now-observed_at)*1000:.0f} ms，允许 0–400 ms）")
    if not 0 <= now - feedback.stamp <= .15:
        raise ValueError(f"CAN 反馈时间戳超出范围（{(now-feedback.stamp)*1000:.0f} ms，允许 0–150 ms）")
    if direct_mit and (not timed or not feedback.ready or recovery_origin is not None or wrist_home):
        raise ValueError("MIT 直发需要当前 MIT 反馈和策略通道")
    if (not (feedback.ready or (change_mode and feedback.js_ready)) or not all(map(math.isfinite, feedback.qd))
            or (not direct_mit and max(map(abs, feedback.qd)) > (3. if timed else .55))):
        raise ValueError("右从臂模式、使能状态或关节速度异常")
    if len(target) != 8 or not all(map(math.isfinite, target)):
        raise ValueError("无效的策略目标")
    if m_entry:
        expected = [*m_entry_seed(feedback), feedback.width]
        if (not change_mode or timed or direct_mit or wrist_home or recovery_origin is not None
                or feedback.q[3] < J4_NEAR or list(target) != expected):
            raise ValueError("J4 起点修正只允许 M 首条向内目标，保持其余轴和夹爪")
    elif previous_j4 is not None and feedback.q[3] > J4_HIGH:
        if (not change_mode or not feedback.js_ready or timed or direct_mit or wrist_home
                or recovery_origin is not None or not feedback.q[3]-HOME_MAX_LEAD-1e-12 <= target[3] <= previous_j4):
            raise ValueError("M 回位期间 J4 目标只能保持或继续向内")
        check_limits(feedback.q, j2_entry=True, j4_entry=True)
    else:
        check_limits(feedback.q, j2_entry=recovery_origin is not None or change_mode)
    check_limits(target[:7], "指令目标")
    if recovery_origin is not None:
        if (any(target[i] != recovery_origin.q[i] for i in (0, 2, 3, 4, 5, 6))
                or target[7] != recovery_origin.width):
            raise ValueError("J2 回正期间其余关节和夹爪目标必须保持")
        if not max(J2_LOW, feedback.q[1]) <= target[1] <= min(J2_RECOVERED, feedback.q[1]+HOME_MAX_LEAD):
            raise ValueError("J2 回正目标必须在限位内、小步向内")
        if target[1] > feedback.q[1] + J2_MAX_LEAD:
            echo = getattr(feedback, "j2_mit_target", None)
            if echo is None or abs(target[1] - echo) > J2_SLEW * .45 + MIT_POSITION_QUANTUM:
                raise ValueError("J2 CAN 回显尚未跟上，停止推进")
    for i, (cmd, angle) in enumerate(zip(target[:7], feedback.q)):
        gap = abs(cmd-angle)
        if i == 5 and wrist_home and recovery_origin is None:
            if gap > WRIST_HOME_LEAD + 1e-12:
                raise ValueError("J6 起姿目标超出 3° 跟踪范围")
            if gap > HOME_MAX_LEAD:
                echo = getattr(feedback, "j6_mit_target", None)
                if echo is None or not abs(echo-cmd) <= WRIST_HOME_SPEED*.45 + MIT_POSITION_QUANTUM:
                    raise ValueError("J6 未取得相符的 CAN 发送回显，停止移动")
        elif not direct_mit and gap > (TIMED_ARM_GAP if timed else .024):
            raise ValueError("关节目标偏离最新反馈")
    gap = TIMED_WIDTH_GAP if timed else .004
    if direct_mit and os.environ.get("BRIAN_STUDENT_TOPCAM") in ("student", "wide", "centered"):
        from sim.piper_fast_grasp.student_trial import jaw_gap_limit
        gap = jaw_gap_limit(target[7], feedback.width, fast_close=True, normal=gap)
    if not 0 <= target[7] <= .1 or abs(target[7]-feedback.width) > gap:
        raise ValueError("夹爪目标偏离最新开度")


def bound_interface():
    binding = os.environ["NERO_RIGHT_FOLLOWER_CAN"]
    if not binding.startswith("serial:"):
        raise ValueError("右从臂需要 USB 序列号绑定")
    return resolve_can(binding[7:])


def require_follower(interface):
    if {ns for ns, port in local_controllers() if port == interface} != {NS}:
        raise ValueError("请先在 tui → 2 → 1 启动 right follower，再选 5 连接")


def preflight(interface, *, restore_gripper=False, m_entry=False, initial=False):
    from scripts.produce_wrist.startup import initial_feedback
    require_follower(interface)
    state = initial_feedback(snapshot, interface) if initial else snapshot(interface)
    if not state.ready:
        raise ValueError("right follower 尚未报告七轴和夹爪均已使能且处于 MIT 模式")
    if m_entry:
        m_entry_seed(state)
    else:
        check_limits(state.q, j2_entry=True)
    if max(map(abs, state.qd)) > .1:
        raise ValueError("请待右从臂静止后再接入 Student")
    if not 0 <= state.width <= .1:
        raise ValueError("夹爪开度反馈超出 0–100 mm")
    if not restore_gripper and state.width < .06:
        raise ValueError("请先将空夹爪开到 60–100 mm（训练值 76 mm）")


def _discovery_pending(owners):
    return not owners or (len(owners) == 1 and (
        owners[0][0] == "_NODE_NAMESPACE_UNKNOWN_" or owners[0][1] == "_NODE_NAME_UNKNOWN_"))


def mux_identity(node, *, discovery_timeout=0.):
    deadline = time.monotonic() + discovery_timeout
    while True:
        endpoints = node.get_publishers_info_by_topic(MUX + "/selected")
        owners = [(x.node_namespace, x.node_name) for x in endpoints]
        if owners == [(NS, "joint_cmd_mux_node")]:
            return bytes(endpoints[0].endpoint_gid).hex()
        # DDS may report the writer's GID before the ROS graph cache knows its name.
        remaining = deadline - time.monotonic()
        if not _discovery_pending(owners) or remaining <= 0:
            raise ValueError(f"未找到唯一的 right follower 指令选择节点：发现 {len(owners)} 个发布端 {owners}")
        rclpy.spin_once(node, timeout_sec=min(.025, remaining))


class FollowerReceipt:
    def __init__(self, node, prefix):
        self.node = node
        self.token = prefix + uuid4().hex
        self.reply = None
        self.topic = NS + "/" + RECEIPT_TOPIC
        self.sub = node.create_subscription(JointState, self.topic, self.receive, 1)

    def receive(self, msg):
        if msg.header.frame_id == self.token:
            self.reply = msg

    def wait_ready(self, pub, *, timeout=2.):
        deadline = time.monotonic() + timeout
        while True:
            owners = self.node.get_publishers_info_by_topic(self.topic)
            names = [(x.node_namespace, x.node_name) for x in owners]
            writers, readers = self.sub.get_publisher_count(), pub.get_subscription_count()
            if names == [(NS, "nero_ctrl_node")] and writers == readers == 1:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValueError(f"right follower 回执端点未就绪，回执发布端 {names}，"
                                 f"已匹配回执发布端 {writers} 个、指令订阅端 {readers} 个")
            rclpy.spin_once(self.node, timeout_sec=min(.03, remaining))

    def send(self, pub, msg, timeout, *, keep=False):
        self.reply = None
        msg.header.frame_id = self.token
        pub.publish(msg)
        deadline = time.monotonic() + timeout
        while self.reply is None and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=.01)
        if self.reply is None or self.reply.position != msg.position or self.reply.name != msg.name:
            raise ValueError("未收到 right follower 对本条消息的匹配回执")
        if not keep:
            self.node.destroy_subscription(self.sub)


def probe_follower(node):
    """Exercise the mux and the ready follower callback without a joint setpoint."""
    pub = node.create_publisher(JointState, CMD, 1)
    try:
        receipt = FollowerReceipt(node, JS_PROBE_PREFIX)
        receipt.wait_ready(pub)
        try:
            receipt.send(pub, JointState(), 1.)
        except ValueError as exc:
            raise ValueError("未收到 right follower 的 JS 回位能力回执，请从 teleop 重启 right follower") from exc
        node.get_logger().info("right follower 已回执空探针，指令链路已通。")
    finally:
        node.destroy_publisher(pub)


class GravityFeedback:
    def __init__(self, node):
        self.node = node
        self.received_at = None
        self.stamp = None
        self.sub = node.create_subscription(JointState, GRAVITY_TOPIC, self.receive, 1)

    def receive(self, msg):
        self.received_at = time.monotonic()
        self.stamp = None
        if (list(msg.name[:7]) == JOINT_NAMES and len(msg.effort) >= 7
                and all(map(math.isfinite, msg.effort[:7]))):
            self.stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def require_fresh(self):
        # A collision sweep can outlast the sample. spin_once may dispatch an
        # unrelated callback first. Only a valid, source-stamped frame can pass.
        deadline = time.monotonic() + .05
        timeout = 0.
        while True:
            rclpy.spin_once(self.node, timeout_sec=timeout)
            age = None if self.stamp is None else time.time() - self.stamp
            if age is not None and -.02 <= age <= .25:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            timeout = min(.01, remaining)
        if self.received_at is None:
            detail = "尚未收到消息"
        else:
            elapsed = (time.monotonic() - self.received_at) * 1000
            source = "关节名称或力矩无效" if age is None else f"源帧年龄 {age*1000:.0f} ms"
            detail = f"{source}，距最近一次接收 {elapsed:.0f} ms"
        raise ValueError(f"右从臂重力补偿反馈不可用：{detail}，已匹配发布端 {self.sub.get_publisher_count()} 个")


def connect_sender(node, interface, *, expected_mux=None, confirm_first=False, homing=False, policy=False, timed_policy=False):
    require_follower(interface)
    expected_mux = expected_mux or os.environ.get("BRIAN_STUDENT_MUX_ID")
    selected = []
    gravity = GravityFeedback(node)
    def selection(msg):
        selected[:] = [msg.data]

    node.create_subscription(String, MUX + "/selected", selection,
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    pub = node.create_publisher(JointState, CMD, 1)
    receipt = FollowerReceipt(node, COMMAND_PREFIX) if confirm_first or policy else None
    if receipt:
        # RUN starts a new DDS participant. Allow for discovery before any
        # probe or command, without extending the runtime receipt deadline.
        receipt.wait_ready(pub, timeout=4. if policy else 2.)
    deadline = time.monotonic()+2
    while (not selected or gravity.stamp is None) and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.05)

    def owners(topic, pubs):
        lookup = node.get_publishers_info_by_topic if pubs else node.get_subscriptions_info_by_topic
        return [(x.node_namespace, x.node_name) for x in lookup(topic)]

    mux = [(NS, "joint_cmd_mux_node")]
    routes = [(CMD, False, mux), (CMD, True, [("/", node.get_name())]),
              (MUX + "/output", True, mux), (MUX + "/output", False, [(NS, "nero_ctrl_node")]),
              (MUX + "/selected", True, mux), (GRAVITY_TOPIC, True, [(NS, "nero_gravity_node")])]

    def check_route(*, startup=False):
        deadline = time.monotonic() + (2. if startup else 0.)
        while True:
            gravity.require_fresh()
            if selected[-1:] != [CMD]:
                raise ValueError(f"right follower 未选择 Student，当前指令源 {selected[-1:]}")
            if expected_mux and mux_identity(node, discovery_timeout=max(0., deadline-time.monotonic())) != expected_mux:
                raise ValueError("right follower 已重新启动，请重新进入部署")
            for topic, publishers, expected in routes:
                found = owners(topic, publishers)
                if found != expected:
                    remaining = deadline - time.monotonic()
                    if not _discovery_pending(found) or remaining <= 0:
                        kind = "发布端" if publishers else "订阅端"
                        raise ValueError(f"right follower 指令通道 {topic} 的{kind}应为 {expected}，实际 {found}")
                    rclpy.spin_once(node, timeout_sec=min(.025, remaining))
                    break
            else:
                if selected[-1:] != [CMD]:
                    raise ValueError("right follower 已切换指令来源")
                return

    check_route(startup=True)
    if timed_policy:
        if not policy:
            raise ValueError("定时策略探针需要 Student 指令路由")
        receipt.token = TIMED_PROBE_PREFIX + uuid4().hex
        probe = JointState()
        probe.header.stamp = node.get_clock().now().to_msg()
        try:
            receipt.send(pub, probe, .25, keep=True)
        except ValueError as exc:
            raise ValueError("未收到定时策略能力回执，请从 teleop 重启已更新的 right follower") from exc

    previous_j4 = None

    def publish(target, observed_at, state, *, recovery_origin=None, wrist_home=False, mode=None, m_entry=False, running_target=False):
        nonlocal receipt, previous_j4
        if m_entry and (not homing or policy or mode != "js" or receipt is None):
            raise ValueError("J4 起点修正仅限 M 回位通道的首条 JS 指令")
        direct_mit = mode == "direct_mit"
        timed = direct_mit or mode in ("timed_js", "timed_mit")
        if timed:
            if not timed_policy:
                raise ValueError("定时策略需要已验证能力的 RUN 指令桥")
            mode = "js" if mode == "timed_js" else "mit"
        if wrist_home and (not homing or recovery_origin is not None):
            raise ValueError("仅起姿的 J6 对齐和保持阶段允许使用腕部跟踪范围")
        if policy and mode not in ("js", "mit"):
            raise ValueError("Student 需要明确的 JS 或 MIT 保持指令")
        if mode is not None and (not (homing or policy) or mode not in ("js", "mit") or wrist_home or recovery_origin):
            raise ValueError("控制模式切换仅限已接入的回位或 Student 会话")
        check_route()
        validate(target, observed_at, state, recovery_origin=recovery_origin, wrist_home=wrist_home,
                 change_mode=mode is not None, timed=timed, direct_mit=direct_mit, m_entry=m_entry,
                 previous_j4=previous_j4 if mode == "js" else None)
        if policy:
            check_limits(state.q)
            max_age = MAX_POSE_AGE if direct_mit else .15
            if time.monotonic() > observed_at + max_age:
                if (mode == "js" and state.js_ready) or (direct_mit and running_target):
                    # No ROS message has been published. Only a running target
                    # may be skipped; mode-entry and hold must be confirmed.
                    return False
                raise ValueError(f"发送前观测已过期（上限 {max_age*1000:.0f} ms）")
        msg = JointState()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.name = NAMES
        msg.position = target
        if mode is not None:
            prefix = JS_PREFIX if mode == "js" else MIT_HOLD_PREFIX
            if direct_mit:
                from piper_nero_teleop.student_receipt import DIRECT_MIT_PREFIX
                prefix = DIRECT_MIT_PREFIX
            elif timed:
                prefix = TIMED_JS_PREFIX if mode == "js" else TIMED_HOLD_PREFIX
            msg.header.frame_id = prefix
            if receipt is not None:
                receipt.token = prefix + uuid4().hex
        # MIT follower uses its configured gripper force (1.5 N).
        if receipt is None:
            pub.publish(msg)
        else:
            receipt.send(pub, msg, .15 if policy else .25, keep=policy)
            if policy:
                return
            receipt = None
            node.get_logger().info(f"right follower 已接收首条关节目标，J2 {math.degrees(target[1]):.3f}°。")
        if m_entry or previous_j4 is not None:
            previous_j4 = target[3] if mode == "js" and state.q[3] >= J4_NEAR else None
    return publish


def run(node, output):
    interface = bound_interface()
    if not os.environ.get("BRIAN_STUDENT_MUX_ID"):
        raise ValueError("请从 TUI 的 M 回位、RUN 确认流程接入 Student")
    from student_policy_bridge import policy_pipe
    publish = connect_sender(node, interface, policy=True, timed_policy=True)

    def return_home(stopped):
        from student_js_home import home_workspace, prepare_start
        from student_start_pose import TOPCAM_SCENE

        def send(*args, **kwargs):
            if publish(*args, **kwargs) is False:
                raise ValueError("回位指令观测已过期")

        # Regular js/mit receipts on the same mux route. Use 3% JS feedback
        # during homing, separately from the live 100% timed policy stream.
        return prepare_start(lambda: snapshot(interface), lambda: send, execute=True,
                             scene_path=TOPCAM_SCENE, return_stop=stopped,
                             **home_workspace(os.environ.get("BRIAN_STUDENT_TOPCAM")))

    with LiveFeedback(interface, js_percent=100) as feedback:
        policy_pipe(feedback.read, publish, sys.stdin, output, return_home=return_home)


if __name__ == "__main__":
    if sys.argv[1:] == ["bridge"]:
        # Dedicate the original pipe to replies, including when native ROS libraries log.
        output = os.fdopen(os.dup(1), "w", buffering=1)
        os.dup2(2, 1)
    rclpy.init()
    node = rclpy.create_node(f"student_right_commands_{os.getpid()}")
    try:
        if sys.argv[1:] == ["bridge"]:
            run(node, output)
        elif sys.argv[1:] in (["start-pose"], ["check-start-path"]):
            from student_start_pose import prepare_start
            interface = bound_interface()
            execute = sys.argv[1] == "start-pose"
            if not execute:
                from student_js_home import prepare_start
            if execute:
                preflight(interface)
            prepare_start(lambda: snapshot(interface, observe_homing_commands=execute),
                          lambda: connect_sender(node, interface, homing=True), execute=execute,
                          report=node.get_logger().info)
        else:
            raise ValueError("未知的 Student 操作")
    except (KeyboardInterrupt, EOFError):
        print("已取消，停止发送新目标。")
        sys.exit(2)
    except (OSError, RuntimeError, ValueError) as exc:
        node.get_logger().error(f"部署指令通道：{exc}")
        sys.exit(1)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
