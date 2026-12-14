"""Supervise a right NERO leader/follower pair from one terminal."""
from contextlib import ExitStack, contextmanager, suppress
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState
from std_msgs.msg import String
import yaml

from dual_can import prepare

ROOT = Path(__file__).resolve().parents[1]
MASTER = "/master_right/joint_states_single"
FOLLOWER = "/slave_right/joint_states_single"
COMMAND = "/slave_right/joint_cmd_mux/output"
SELECTED = "/slave_right/joint_cmd_mux/selected"


def local_controllers(*, process_group=None):
    """Also find drivers that own a CAN device but are still starting or use another ROS domain."""
    controllers = set()
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if (proc / "comm").read_text().strip() != "nero_ctrl_node":
                continue
            if process_group is not None and os.getpgid(int(proc.name)) != process_group:
                continue
            args = os.fsdecode((proc / "cmdline").read_bytes()).split("\0")
            ns = next((word.removeprefix("__ns:=") for word in args if word.startswith("__ns:=")), "")
            for key, value in zip(args, args[1:]):
                if key == "--params-file":
                    # ROS launch can emit tagged tuples. BaseLoader reads values as plain strings.
                    params = yaml.load(Path(value).read_bytes(), Loader=yaml.BaseLoader)
                    for entry in params.values():
                        channel = entry.get("ros__parameters", {}).get("can_port")
                        if channel:
                            controllers.add((ns, channel))
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return controllers


@contextmanager
def driver(role):
    print(f"正在启动右侧 {role}…", flush=True)
    proc = subprocess.Popen([ROOT / "scripts/run_teleop_dual.sh", role],
                            start_new_session=True, stdin=subprocess.DEVNULL)
    try:
        yield proc
    finally:
        for sig, timeout in ((signal.SIGINT, 20), (signal.SIGTERM, 5), (signal.SIGKILL, 2)):
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, sig)
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                continue
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                break


def run(node):
    if os.environ.get("NERO_TELEOP_SCOPE") != "right":
        raise RuntimeError("请通过 tui 或 ./teleop right pair 启动")
    ports = {os.environ["NERO_RIGHT_LEADER_CAN"], os.environ["NERO_RIGHT_FOLLOWER_CAN"]}
    for namespace, channel in local_controllers():
        if channel in ports or namespace in ("/slave_right", "/master_right"):
            raise RuntimeError(f"已有机械臂驱动 {namespace} 使用 {channel}，请先退出该驱动。")

    last = {}
    source = []
    def stamped(topic, msg):
        if len(msg.position) >= 7:
            last[topic] = time.monotonic()

    for topic in (FOLLOWER, MASTER, COMMAND):
        node.create_subscription(JointState, topic, lambda msg, t=topic: stamped(t, msg),
                                 qos_profile_sensor_data)
    def selected(msg):
        source[:] = [msg.data]
    node.create_subscription(String, SELECTED, selected,
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    discovery = time.monotonic() + 2
    while time.monotonic() < discovery:
        rclpy.spin_once(node, timeout_sec=0.1)
    if any(node.count_publishers(t) for t in (FOLLOWER, MASTER, COMMAND, SELECTED)):
        raise RuntimeError("当前 ROS 域已有右侧遥操作发布者，请先退出已有遥操作。")
    prepare("pair")
    with ExitStack() as owned:
        drivers = []
        def spin():
            if any(p.poll() is not None for p in drivers):
                raise RuntimeError("遥操作驱动已退出，请检查上方日志。")
            rclpy.spin_once(node, timeout_sec=0.1)

        def missing(topics):
            now = time.monotonic()
            return [t for t in topics if now - last.get(t, float("-inf")) > 3]

        for role in ("follower", "leader"):
            drivers.append(owned.enter_context(driver(role)))
            topics = (FOLLOWER,) if role == "follower" else (FOLLOWER, MASTER, COMMAND)
            deadline = time.monotonic() + 45
            while True:
                spin()
                pending = missing(topics)
                if role == "leader" and source != [MASTER]:
                    pending.append(SELECTED)
                if not pending:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("等待有效反馈或遥操作指令超时：" + "、".join(pending))
        print("右臂 1 对 1 遥操作已就绪。按 Ctrl+C 停止。", flush=True)
        while True:
            spin()
            if missing(topics) or source != [MASTER]:
                raise RuntimeError("右臂反馈或遥操作指令已中断，正在结束驱动。")


def main():
    def interrupted(*_):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    runtime = Path.home() / ".cache/agilx-teleop"
    runtime.mkdir(parents=True, exist_ok=True)
    with (runtime / "right.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("右侧遥操作已在另一个终端运行。") from None
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        try:
            node = rclpy.create_node(f"brian_right_teleop_{os.getpid()}")
            try:
                run(node)
            finally:
                node.destroy_node()
        finally:
            rclpy.try_shutdown()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("右臂遥操作已停止。")
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))
