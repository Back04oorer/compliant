"""Run Student using the right follower already started by teleop."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import termios
import time

import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String
from std_srvs.srv import SetBool

from student_feedback import snapshot
from student_right_bridge import CMD, MUX, NS, bound_interface, connect_sender, mux_identity, preflight, probe_follower, require_follower
from student_js_home import TRAINING_WIDTH, prepare_start, check_home
from student_start_pose import training_goal

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "scripts/student_right"


@contextmanager
def preview_process(env):
    proc = subprocess.Popen([LAUNCH, "preview", "--after-homing"], start_new_session=True,
                            stdin=subprocess.DEVNULL, env=env)
    try:
        yield proc
    finally:
        # The preview and its command bridge share this group. The follower
        # belongs to teleop and is never included in cleanup.
        for sig, grace in ((signal.SIGINT, 8), (signal.SIGTERM, 3), (signal.SIGKILL, 2)):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                break
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline:
                proc.poll()
                try:
                    os.killpg(proc.pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(.05)
            else:
                continue
            break
        proc.wait(timeout=2)


def deploy(node):
    if not sys.stdin.isatty() or not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        raise RuntimeError("请在图形桌面的终端运行 tui")
    interface = bound_interface()
    client = node.create_client(SetBool, MUX + "/student_control")
    owner = os.environ.get("BRIAN_TUI_FOLLOWER_PID")
    if owner:
        deadline = time.monotonic() + 20
        while not client.wait_for_service(timeout_sec=.2):
            if time.monotonic() >= deadline or not Path(f"/proc/{int(owner)}").exists():
                raise RuntimeError("right follower 启动未就绪，请在启动从臂的 tui 主菜单选 2 → 3 查看日志")
    else:
        require_follower(interface)
    if not client.wait_for_service(timeout_sec=3):
        raise RuntimeError("未发现 right follower 的 Student 接口，请确认 follower 已用当前版本启动，且 ROS 域一致")
    if owner:
        # The mux can be ready before the follower finishes enabling and
        # publishes its first gravity-compensated sample.
        while node.count_publishers(NS + "/joint_states_single") != 1:
            if time.monotonic() >= deadline:
                raise RuntimeError("right follower 关节反馈启动超时")
            rclpy.spin_once(node, timeout_sec=.1)
    preflight(interface, restore_gripper=True)
    original_mux = mux_identity(node, discovery_timeout=2.)
    probe_follower(node)
    selection = []
    node.create_subscription(String, MUX + "/selected", lambda msg: selection.append(msg.data),
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def switch(acquire):
        if mux_identity(node) != original_mux:
            raise RuntimeError("right follower 已重启，部署结束")
        pending = client.call_async(SetBool.Request(data=acquire))
        rclpy.spin_until_future_complete(node, pending, timeout_sec=2)
        if not pending.done():
            raise TimeoutError("right follower 指令来源切换未应答")
        result = pending.result()
        if not result.success:
            raise ValueError(result.message)
        return result.message

    def check_route():
        rclpy.spin_once(node, timeout_sec=.01)
        if (mux_identity(node) != original_mux or selection[-1:] != [CMD]
                or node.count_publishers(NS + "/joint_states_compensated") != 1
                or node.count_subscribers(MUX + "/output") != 1):
            raise RuntimeError("right follower 已退出、重启或已切换指令来源")

    homing = rclpy.create_node(f"student_right_homing_{os.getpid()}")
    attempted = False
    def connect():
        nonlocal attempted
        preflight(interface, restore_gripper=True)
        attempted = True
        try:
            switch(True)
        except ValueError:
            attempted = False  # The mux explicitly refused this request.
            raise
        return connect_sender(homing, interface, expected_mux=original_mux, confirm_first=True, homing=True)

    try:
        try:
            print("已连接 teleop 的 right follower。M 确认移动到训练起始姿态。", flush=True)
            arrived = prepare_start(lambda: snapshot(interface),
                                    connect, execute=True, report=node.get_logger().info)
        finally:
            homing.destroy_node()
        if not arrived:
            return
        # Consume the mux selection published during homing before monitoring it.
        deadline = time.monotonic() + 1
        while selection[-1:] != [CMD] and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)
        check_route()
        goal = training_goal()
        check_home(snapshot(interface), goal, TRAINING_WIDTH)
        fd = sys.stdin.fileno()
        termios.tcflush(fd, termios.TCIFLUSH)
        print("右臂到位并保持。输入 RUN 进入 Student，回车结束部署 > ", end="", flush=True)
        while not select.select([fd], [], [], .15)[0]:
            check_route()
            check_home(snapshot(interface), goal, TRAINING_WIDTH)
        if sys.stdin.readline().strip().upper() != "RUN":
            return
        check_route()
        check_home(snapshot(interface), goal, TRAINING_WIDTH)
        env = dict(os.environ, BRIAN_STUDENT_MUX_ID=original_mux)
        with preview_process(env) as preview:
            while preview.poll() is None:
                check_route()
                time.sleep(.1)
            if preview.returncode:
                raise RuntimeError("Student 预览已中断")
    finally:
        if attempted:
            print(switch(False), flush=True)


def main():
    runtime = Path.home() / ".cache/agilx-teleop"
    runtime.mkdir(parents=True, exist_ok=True)
    with (runtime / "student_right.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("已有右臂 Student 部署正在运行") from None
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        node = rclpy.create_node(f"student_right_session_{os.getpid()}")
        try:
            deploy(node)
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
            node.get_logger().error(f"Student 部署中断：{exc}")
            raise SystemExit(1) from exc
        finally:
            node.destroy_node()
            rclpy.try_shutdown()


if __name__ == "__main__":
    def cancel(*_):
        raise KeyboardInterrupt
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, cancel)
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n已结束部署。")
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"Student 部署：{exc}")
