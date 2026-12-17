"""Run Student using the right follower already started by teleop."""
import argparse
from contextlib import ExitStack, contextmanager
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
from student_js_home import TRAINING_WIDTH, prepare_start, check_home, home_workspace
from student_start_pose import TOPCAM_SCENE, training_goal

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "scripts/student_right"


@contextmanager
def preview_process(env, *, preload=False):
    args = [LAUNCH, "preview", "--after-homing"]
    if env.get("BRIAN_STUDENT_TOPCAM"):
        args.extend(["--topcam", env["BRIAN_STUDENT_TOPCAM"]])
    elif env.get("BRIAN_STUDENT_MIT") == "1":
        args.append("--mit-sysid")
    if preload:
        args.append("--wait-run")
    proc = subprocess.Popen(args, start_new_session=True,
                            stdin=subprocess.PIPE if preload else subprocess.DEVNULL, env=env)
    try:
        yield proc
    finally:
        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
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


def check_parameters(node, name, expected):
    from rcl_interfaces.srv import GetParameters
    from rclpy.parameter import parameter_value_to_python
    client = node.create_client(GetParameters, f"{NS}/{name}/get_parameters")
    try:
        if not client.wait_for_service(timeout_sec=2.):
            raise ValueError(f"无法核对右从臂 {name} 配置")
        future = client.call_async(GetParameters.Request(names=list(expected)))
        rclpy.spin_until_future_complete(node, future, timeout_sec=2.)
        response = future.result() if future.done() else None
        if response is None:
            raise ValueError(f"读取 {name} 参数超时")
        values = [parameter_value_to_python(p) for p in response.values]
        # Jazzy returns an empty response for the entire group on an undeclared parameter.
        if len(values) != len(expected):
            if "student_direct_mit_prefix" in expected:
                raise ValueError("当前右从臂未确认 student_direct_mit_prefix，请使用候选目录的 right follower")
            raise ValueError(f"右从臂 {name} 参数不全")
        for key, value in zip(expected, values, strict=True):
            if isinstance(expected[key], list):
                value = list(value) if value is not None else None
            if value != expected[key]:
                raise ValueError(f"右从臂 {key} 实测 {value}，MIT 采集配置要求 {expected[key]}")
    finally:
        node.destroy_client(client)


def check_mit_follower(node, *, topcam=False):
    """Read, never tune, the running follower before taking over the mux."""
    try:
        from piper_nero_teleop.student_receipt import DIRECT_MIT_PREFIX
    except ImportError as exc:
        raise ValueError("当前安装缺少 MIT 直发接口，请使用候选目录的驱动") from exc
    expected = dict(follower_control_mode="mit_gravity", follower_mit_enable_gravity=True,
                    control_rate=200., max_joint_step=0., gripper_range=.1, gripper_val_multiple=1.,
                    follower_mit_kp=[8., 8., 8., 8., 6., 5., 3.],
                    follower_mit_kd=[.8, .8, .8, .7, .5, .4, .3],
                    follower_gravity_torque_scale=[1.]*7)
    direct = dict(student_direct_mit_prefix=DIRECT_MIT_PREFIX)
    if not topcam:
        check_parameters(node, "nero_ctrl_node", {**expected, **direct})
        return
    expected.update(follower_mit_max_torque_abs=[18., 18., 18., 14., 8., 8., 8.],
                    gripper_follow_force_default=1.5)
    check_parameters(node, "nero_ctrl_node", expected)
    check_parameters(node, "nero_gravity_node", dict(gravity_joint_scale=[1., .96, .97, .95, 1., 1., 1.]))
    print(f"MIT 重力补偿 200 Hz，Kp {expected['follower_mit_kp']}，Kd {expected['follower_mit_kd']}", flush=True)
    check_parameters(node, "nero_ctrl_node", direct)


def check_topcam(node, *, policy="student"):
    """Passive CAN snapshots and ROS parameter reads only. No probes or mux selection."""
    interface = bound_interface()
    preflight(interface, restore_gripper=True, m_entry=policy == "centered")
    prepare_start(lambda: snapshot(interface), None, execute=False, scene_path=TOPCAM_SCENE, **home_workspace(policy))
    check_mit_follower(node, topcam=True)
    mux_identity(node, discovery_timeout=2.)
    print("TopCam 只读检查完成，未接管右臂。")


def deploy(node, *, mit=False, topcam=None):
    mit = mit or bool(topcam)
    if not sys.stdin.isatty() or not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        raise RuntimeError("请在图形桌面的终端运行 tui")
    interface = bound_interface()
    client = node.create_client(SetBool, MUX + "/student_control")
    owner = os.environ.get("BRIAN_TUI_FOLLOWER_PID")
    if owner:
        deadline = time.monotonic() + 20
        while not client.wait_for_service(timeout_sec=.2):
            if time.monotonic() >= deadline or not Path(f"/proc/{int(owner)}").exists():
                raise RuntimeError("right follower 启动未就绪，请查看 teleop 菜单的 follower 日志")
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
    preflight(interface, restore_gripper=True, m_entry=topcam == "centered", initial=True)
    if mit:
        check_mit_follower(node, topcam=bool(topcam))
        print("已核对 MIT 配置。回位沿用原流程，单件抓抛使用七轴与夹爪 PPO。", flush=True)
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

    preview = None

    def check_route(*, warming=False):
        if warming and preview is not None and preview.poll() is not None:
            raise RuntimeError("FoundationPose 预加载进程已退出，请检查终端提示")
        rclpy.spin_once(node, timeout_sec=.01)
        if (mux_identity(node) != original_mux or selection[-1:] != [CMD]
                or node.count_publishers(NS + "/joint_states_compensated") != 1
                or node.count_subscribers(MUX + "/output") != 1):
            raise RuntimeError("right follower 已退出、重启或已切换指令来源")

    attempted = False
    def connect():
        nonlocal attempted
        preflight(interface, restore_gripper=True, m_entry=topcam == "centered")
        attempted = True
        try:
            switch(True)
        except ValueError:
            attempted = False  # The mux explicitly refused this request.
            raise
        return connect_sender(homing, interface, expected_mux=original_mux, confirm_first=True, homing=True)

    def release_route():
        if attempted:
            print(switch(False), flush=True)

    with ExitStack() as children:
        children.callback(release_route)
        env = dict(os.environ, BRIAN_STUDENT_MUX_ID=original_mux, BRIAN_STUDENT_MIT=str(int(mit)),
                   BRIAN_STUDENT_TOPCAM=topcam or "")
        if topcam == "centered":
            print("后台加载 FoundationPose，输入 RUN 前不打开相机。", flush=True)
            preview = children.enter_context(preview_process(env, preload=True))
        homing = rclpy.create_node(f"student_right_homing_{os.getpid()}")
        try:
            print("已连接 teleop 的 right follower。M 确认移动到训练起始姿态。", flush=True)
            arrived = prepare_start(lambda: snapshot(interface),
                                    connect, execute=True, report=node.get_logger().info,
                                    scene_path=TOPCAM_SCENE if topcam else None, **home_workspace(topcam))
        finally:
            homing.destroy_node()
        if not arrived:
            return
        # Consume the mux selection published during homing before monitoring it.
        deadline = time.monotonic() + 1
        while selection[-1:] != [CMD] and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)
        check_route(warming=True)
        goal = training_goal(TOPCAM_SCENE) if topcam else training_goal()
        check_home(snapshot(interface), goal, TRAINING_WIDTH)
        fd = sys.stdin.fileno()
        termios.tcflush(fd, termios.TCIFLUSH)
        print("右臂到位并保持。r24 200 Hz 隔离区外供料专用，确认人员远离机械臂、飞行及落点区域。输入 RUN 后相机开启，目标稳定即自动抓抛，空区来料自动续抓，禁止伸手。回车退出 > ", end="", flush=True)
        while not select.select([fd], [], [], .15)[0]:
            check_route(warming=True)
            check_home(snapshot(interface), goal, TRAINING_WIDTH)
        if sys.stdin.readline().strip().upper() != "RUN":
            return
        check_route(warming=True)
        check_home(snapshot(interface), goal, TRAINING_WIDTH)
        if topcam:
            check_mit_follower(node, topcam=True)
        if preview is None:
            preview = children.enter_context(preview_process(env))
        else:
            # Only this private pipe can release the child after operator
            # confirmation, route, home, and follower checks have passed.
            print("RUN 已确认，即将自动抓抛，禁止进入工作区。", flush=True)
            preview.stdin.write(b"RUN\n")
            preview.stdin.close()
        while preview.poll() is None:
            check_route()
            time.sleep(.1)
        if preview.returncode:
            raise RuntimeError("Student 预览已中断")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--mit-sysid", action="store_true")
    group.add_argument("--topcam", choices=("student", "centered", "wide", "04", "06"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check and not args.topcam:
        parser.error("--check 需要 --topcam")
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
            if args.check:
                check_topcam(node, policy=args.topcam)
            else:
                deploy(node, mit=args.mit_sysid, topcam=args.topcam)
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
