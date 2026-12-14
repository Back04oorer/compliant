"""One short read-only ROS 2 subscription. Runs under Jazzy's system Python."""

import json
import os
import sys
import time

TOPIC = "/slave_right/joint_states_single"
NAMES = [f"joint{i}" for i in range(1, 8)] + ["gripper"]


def collect():
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState

    readings = []

    def receive(msg):
        if list(msg.name) != NAMES or len(msg.position) != len(NAMES):
            raise ValueError("右从臂关节顺序与 NERO 不一致。")
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if readings and stamp == readings[-1][0]:
            return
        if not -0.02 <= time.time() - stamp <= 0.15:
            raise ValueError("右从臂反馈已过期，请检查驱动和系统时间。")
        if readings and not 0 < stamp - readings[-1][0] <= 0.10:
            raise ValueError("右从臂反馈中断，请重新采集。")
        readings.append([stamp, *msg.position])

    rclpy.init()
    node = rclpy.create_node(
        f"topcam_pen_{os.getpid()}", enable_rosout=False, start_parameter_services=False
    )
    try:
        node.create_subscription(JointState, TOPIC, receive, qos_profile_sensor_data)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if len(readings) >= 10 and readings[-1][0] - readings[0][0] >= 0.4:
                sources = node.get_publishers_info_by_topic(TOPIC)
                if [(s.node_namespace, s.node_name) for s in sources] != [
                    ("/slave_right", "nero_ctrl_node")
                ]:
                    raise ValueError("需要唯一的右从臂 nero_ctrl_node 反馈源。")
                return readings
        raise ValueError("未收到有效右从臂反馈，请确认右从臂已运行且 ROS 域一致。")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    try:
        print(json.dumps(collect(), allow_nan=False))
    except (ImportError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
