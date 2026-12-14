"""Exercise the installed mux and the deployment flow and follower controller with a simulated motor interface."""
from contextlib import nullcontext
import os
import math
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
import time

import pytest


def test_deploy_uses_existing_follower(monkeypatch, tmp_path):
    rclpy = pytest.importorskip("rclpy")
    pytest.importorskip("pyAgxArm")
    import can
    import numpy as np
    from pyAgxArm import AgxArmFactory, NeroFW, create_agx_arm_config
    from rclpy.executors import SingleThreadedExecutor
    from sensor_msgs.msg import JointState
    from piper_nero_teleop.joint_cmd_mux_node import JointCmdMuxNode
    from piper_nero_teleop.nero_ctrl_node import NeroCtrlNode
    from piper_nero_teleop.teleop_launch_common import _follower_remappings

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "dual_arm_teleop/scripts"))
    monkeypatch.syspath_prepend(str(root / "scripts"))
    import student_deploy as deploy
    import student_right_bridge as bridge
    from student_start_pose import StartPath

    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    monkeypatch.delenv("BRIAN_TUI_FOLLOWER_PID", raising=False)
    monkeypatch.setenv("DISPLAY", ":mock")
    rclpy.init(domain_id=178, args=[
        "--ros-args", "-r", "joint_cmd_mux_node:__ns:=/slave_right",
        "-p", "teleop_joint_topic:=/master_right/joint_states_single",
        "-p", "teleop_gripper_topic:=/master_right/gripper_intent",
        "-p", "policy_topic:=/slave_right/vla_joint_cmd",
        "-r", "nero_ctrl_node:__ns:=/slave_right", "-p", "role:=follower",
        "-p", "follower_control_mode:=mit_gravity",
        "-p", "follower_mit_enable_gravity:=true",
        "-p", "gripper_follow_force_default:=1.5",
        *[arg for src, dst in _follower_remappings(teleop_ns="master_right", robot_ns="slave_right",
                                                  enable_cmd_mux=True)
          for arg in ("-r", f"nero_ctrl_node:{src}:={dst}")],
    ])
    mux = JointCmdMuxNode()
    channel = f"student_handoff_{os.getpid()}"
    monitor = can.Bus(interface="virtual", channel=channel)
    motor = AgxArmFactory.create_arm(create_agx_arm_config(
        robot="nero", firmeware_version=NeroFW.V112, interface="virtual",
        channel=channel, enable_check_can=False))
    motor.connect(start_read_thread=False)
    motor.set_auto_set_motion_mode_enabled(False)
    monkeypatch.setattr(motor, "is_ok", lambda: True)  # encoder/enable feedback is simulated
    def init_fake_arm(driver):
        driver.agx_arm = motor
        driver.gripper = None
        driver.enable_flag = driver.control_ready = True
    monkeypatch.setattr(NeroCtrlNode, "_init_arm", init_fake_arm)
    monkeypatch.setattr(NeroCtrlNode, "_control_loop", lambda self: None)
    monkeypatch.setattr(NeroCtrlNode, "_publisher_loop", lambda self: None)
    sink = NeroCtrlNode()
    gravity = rclpy.create_node("nero_gravity_node", namespace=bridge.NS)
    gravity.declare_parameter("gravity_joint_scale", [1., .96, .97, .95, 1., 1., 1.])
    pub = gravity.create_publisher(JointState, "joint_states_compensated", 1)

    gravity_mode = "fresh"

    def heartbeat():
        if gravity_mode == "silent":
            return
        msg = JointState()
        msg.name = bridge.NAMES
        msg.effort = [0.] * 8
        msg.header.stamp = gravity.get_clock().now().to_msg()
        if gravity_mode == "stale":
            msg.header.stamp.sec -= 1
        pub.publish(msg)

    gravity.create_timer(.025, heartbeat)
    executor = SingleThreadedExecutor()
    for node in (mux, sink, gravity):
        executor.add_node(node)
    worker = Thread(target=executor.spin)
    worker.start()

    def read(*args, **kwargs):
        width = .054 if scenario == "cancel_before_M" else .076
        return SimpleNamespace(q=[0.] * 7, qd=[0.] * 7, ready=True, width=width, stamp=time.monotonic())

    monkeypatch.setattr(bridge, "snapshot", read)
    monkeypatch.setattr(deploy, "snapshot", read)
    monkeypatch.setattr(deploy, "training_goal", lambda *args: np.zeros(7))
    monkeypatch.setattr(deploy, "bound_interface", lambda: "dummy")
    monkeypatch.setattr(bridge, "local_controllers", lambda: {(bridge.NS, "dummy")})
    master_fd, slave_fd = os.openpty()
    terminal = os.fdopen(slave_fd)
    monkeypatch.setattr(deploy.sys, "stdin", terminal)
    real_flush = deploy.termios.tcflush
    def confirm_after_arrival(fd, mode):
        real_flush(fd, mode)
        os.write(master_fd, b"RUN\n" if scenario in ("run", "topcam") else b"\n")
    monkeypatch.setattr(deploy.termios, "tcflush", confirm_after_arrival)
    previews = []
    def preview(env):
        import subprocess
        import sys
        assert env["BRIAN_STUDENT_MUX_ID"]
        assert env["BRIAN_STUDENT_TOPCAM"] == ("student" if scenario == "topcam" else "")
        assert env["BRIAN_STUDENT_MIT"] == ("1" if scenario == "topcam" else "0")
        # RUN starts a separate ROS participant; an in-process node already
        # knows the endpoint names and cannot exercise cold DDS discovery.
        received_at = sink._joint_command_received_at
        child_env = dict(env, ROS_DOMAIN_ID="178", PYTHONPATH=os.pathsep.join(sys.path))
        cold = subprocess.run([sys.executable, "-c", """
import sys, rclpy
from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch
import student_right_bridge as bridge
import student_policy_bridge as policy
rclpy.init()
node = rclpy.create_node("student_test_cold_bridge")
try:
    with (
        patch.object(bridge, "bound_interface", return_value="offline"),
        patch.object(bridge, "local_controllers", return_value={(bridge.NS, "offline")}),
        patch.object(bridge, "LiveFeedback", return_value=nullcontext(SimpleNamespace(read=lambda: None))),
        patch.object(policy, "trial_log", return_value=policy.trial_log(Path(sys.argv[1]))),
    ):
        bridge.run(node, sys.stdout)
finally:
    node.destroy_node()
    rclpy.shutdown()
""", str(tmp_path/"cold-bridge")], input="", capture_output=True, text=True,
                              env=child_env, timeout=12)
        assert cold.returncode == 0, cold.stderr
        assert "READY" in cold.stdout.splitlines()
        assert sink._joint_command_received_at == received_at
        previews.append(scenario)
        return nullcontext(SimpleNamespace(poll=lambda: 0, returncode=0))
    monkeypatch.setattr(deploy, "preview_process", preview)

    def connect_sender(node, *args, **kwargs):
        nonlocal homing_node
        homing_node = node
        if scenario in ("policy_js", "timed_js", "direct_mit"):
            kwargs.update(policy=True, homing=False, timed_policy=scenario != "policy_js")
        return bridge.connect_sender(node, *args, **kwargs)

    homing_node = None
    monkeypatch.setattr(deploy, "connect_sender", connect_sender)

    gripper = None
    def home(read, connect, **kwargs):
        nonlocal gravity_mode, gripper
        assert scenario != "missing_probe_receipt"
        if scenario == "topcam":
            assert kwargs["scene_path"] == deploy.TOPCAM_SCENE
        assert mux.selected_source == "teleop"
        assert sink._joint_command_received_at == before_probe
        assert mux.latest_policy is cached_before_probe
        if scenario == "cancel_before_M":
            return False
        send = connect()
        assert mux.selected_source == "policy" and sink._joint_command_received_at == before_probe
        if scenario == "homing_error":
            raise ValueError("simulated fault")
        state = read()
        if scenario == "direct_mit":
            # Leave the encoders at rest and vary the command by more than
            # the former limits. Verify the V112 output on the virtual bus.
            for angle in (.135, -.09):
                state = read()
                state.qd[0] = 3.5
                with sink._state_lock:
                    sink._current_joint_positions = state.q.copy()
                    sink._latest_joint_stamp = time.time()
                target = [angle, *state.q[1:], state.width]
                send(target, state.stamp, state, mode="direct_mit")
                assert mux.latest_policy is None and not sink._student_js_requested
                assert sink._target_joint_positions == target[:7]
                sink._follower_control_step()
                frames = [monitor.recv(.2) for _ in range(7)]
                assert [f.arbitration_id for f in frames] == list(range(0x15a, 0x161))
                wire = [int.from_bytes(f.data[:2], "big") * 25 / 65535 - 12.5 for f in frames]
                np.testing.assert_allclose(wire, target[:7], atol=25/65535, rtol=0)
            return False
        if scenario in ("policy_js", "timed_js"):
            import json
            import struct
            import rosbag2_py
            from rclpy.serialization import deserialize_message
            from std_msgs.msg import String
            from agx_arm_ctrl.effector import AgxGripperWrapper, GripperStatus
            from student_feedback import Feedback
            from student_policy_bridge import PolicyJS, trial_log
            from sim.piper_fast_grasp.student_trial import StudentTrial
            path = StartPath(reserve_cube=False)
            q, width, js = path.goal.copy(), .076, False
            if gripper is None:
                gripper = AgxGripperWrapper(motor)
                assert gripper.initialize()
            sink.gripper = gripper
            timed = scenario == "timed_js"
            last_js = None
            def feedback():
                return Feedback(q.tolist(), [0.]*7, width, 0., not js, time.monotonic(), js_ready=js)
            def publish(target, stamp, fb, *, mode):
                nonlocal js, q, width, last_js
                with sink._state_lock:
                    sink._current_joint_positions = q.tolist()
                    sink._latest_joint_stamp = time.time()
                    sink._current_gripper_opening = width
                    sink._current_gripper_status = GripperStatus(width=width, position=width)
                if send(target, stamp, fb, mode=mode) is False:
                    return False
                sink._follower_control_step()
                frames = []
                while (frame := monitor.recv(0)) is not None:
                    frames.append(frame)
                jaws = [f for f in frames if f.arbitration_id == 0x159]
                frames = [f for f in frames if f.arbitration_id != 0x159]
                ids = [f.arbitration_id for f in frames]
                if mode in ("js", "timed_js"):
                    last_js = list(target)
                    assert ids[-4:] == [0x155, 0x156, 0x157, 0x170]
                    if not js:
                        assert ids[:2] == [0x151, 0x151] and frames[1].data[1:4] == bytes([1, 100 if timed else 3, 0xAD])
                    angles = [v for f in frames[-4:-1] for v in struct.unpack(">ii", f.data)]
                    angles.append(struct.unpack(">i", frames[-1].data[:4])[0])
                    q = np.deg2rad(np.array(angles)/1000)
                    assert max(abs(q-target[:7])) < .00002
                else:
                    assert ids == [0x151, 0x151, *range(0x15a, 0x161)]
                    assert frames[0].data[1] == 6
                    assert list(target) == last_js
                    assert sink._target_joint_positions == last_js[:7]
                    assert sink._target_gripper_opening == last_js[7]
                    angles = [int.from_bytes(f.data[:2], "big")*25/65535-12.5 for f in frames[2:]]
                    assert np.allclose(angles, last_js[:7], atol=25/65535, rtol=0)
                    if abs(width-last_js[7]) > .001:
                        assert len(jaws) == 1
                        assert int.from_bytes(jaws[0].data[:4], "big", signed=True) == round(last_js[7]*1e6)
                js = mode in ("js", "timed_js")
                if js:
                    width = target[7]

            with trial_log(tmp_path/scenario) as record:
                policy = PolicyJS(feedback, publish, path, record)
                def rpc(op, **kw):
                    if op == "start":
                        return policy.enter(**kw)
                    if op == "hold":
                        return policy.hold(**kw)
                    assert op == "target"
                    return policy.target(kw)

                predictions = []
                def predict(fb, pose, *, previous_opening=None):
                    predictions.append(True)
                    width = fb.width if previous_opening is None else previous_opening
                    joints = np.array(fb.q)
                    if timed:
                        joints[0] += .032
                    else:
                        joints += .002
                    return np.zeros(5), np.r_[joints, width-.001], None
                ctrl = SimpleNamespace(timed=timed, profile="open_first_followup", env=SimpleNamespace(start_joints=path.goal, joint_speed=3.), predict=predict,
                                       check=lambda *args: None, check_segment=lambda *args: None)
                trial = StudentTrial(ctrl, None, rpc)
                pose = np.array([0., 0., .02, 1., 0., 0., 0.])
                trial.start("step", feedback(), pose, time.monotonic())
                receipt_at = sink._joint_command_received_at
                stale = dict(target=[*q, width], image_time=time.monotonic()-.17, phase="step", action_id=1)
                assert policy.target(stale) == "wait_for_pose"
                assert sink._joint_command_received_at == receipt_at and monitor.recv(0) is None
                for _ in range(200):
                    time.sleep(.02)
                    trial.tick(feedback(), pose, time.monotonic())
                    if trial.mode == "idle":
                        break
                assert trial.mode == "idle" and not js and len(predictions) == (11 if timed else 10)
                trial.start("run", feedback(), pose, time.monotonic())
                for _ in range(4):
                    time.sleep(.02)
                    trial.tick(feedback(), pose, time.monotonic())
                assert js and trial.steps == 14
                # Under load, the physical opening and encoders lag the command.
                assert last_js[7] < .076
                width = last_js[7]+.002
                q = np.array(last_js[:7])+.003
                trial.stop("S", keep_target=True)
                assert not js
                trial.tick(feedback(), pose, time.monotonic())
            reader = rosbag2_py.SequentialReader()
            reader.open(rosbag2_py.StorageOptions(uri=str(next((tmp_path/scenario).iterdir())), storage_id="mcap"),
                        rosbag2_py.ConverterOptions("", ""))
            events = []
            while reader.has_next():
                _, data, _ = reader.read_next()
                events.append(json.loads(deserialize_message(data, String).data))
            assert sum(e["event"] == "target_skipped" for e in events) == 1
            transitions = [e["event"] for e in events if e["event"] not in ("target_accepted", "target_skipped")]
            assert transitions == ["js_confirmed", "mit_confirmed"]*2
            assert {e["action_id"] for e in events if e.get("phase") == "step"} == set(range(1, 11))
            assert [e["action_id"] for e in events if e.get("phase") == "run"] == [11, 12, 13, 14]
            assert all(e["profile"] == ("open_first_followup" if timed else None)
                       for e in events if e["event"] == "js_confirmed")
            assert events[-1]["reason"] == "S"
            assert events[-1]["kept_js_target"] and events[-1]["target"] == last_js
            assert events[-1]["feedback"]["width"] == last_js[7]+.002
            sink.gripper = None
            return False
        if scenario in ("js_wire", "js_watchdog"):
            sink._latest_joint_stamp = time.time()
            target = [*.001 * np.arange(1., 8.), state.width]
            send(target, state.stamp, state, mode="js")
            sink._follower_control_step()
            frames = [monitor.recv(.2) for _ in range(6)]
            assert [f.arbitration_id for f in frames] == [0x151, 0x151, 0x155, 0x156, 0x157, 0x170]
            assert frames[1].data[1:4] == bytes([1, 3, 0xAD])
            import struct
            angles = [v for f in frames[2:5] for v in struct.unpack(">ii", f.data)]
            angles.append(struct.unpack(">i", frames[5].data[:4])[0])
            assert np.allclose(np.deg2rad(np.array(angles)/1000), target[:7], atol=.00002)
            assert mux.latest_policy is None
            sink._follower_control_step()
            repeat = [monitor.recv(.2) for _ in range(5)]
            assert [f.arbitration_id for f in repeat] == [0x151, 0x155, 0x156, 0x157, 0x170]
            assert repeat[0].data == frames[1].data
            if scenario == "js_watchdog":
                sink._joint_command_received_at -= .4
                sink._latest_joint_stamp = time.time()
            else:
                state = read()
                state.ready, state.js_ready = False, True
                send([*state.q, state.width], state.stamp, state, mode="mit")
                deadline = time.monotonic()+.5
                while sink._student_js_requested and time.monotonic() < deadline:
                    time.sleep(.005)
            sink._follower_control_step()
            frames = [monitor.recv(.2) for _ in range(9)]
            assert [f.arbitration_id for f in frames] == [0x151, 0x151, *range(0x15a, 0x161)]
            assert frames[0].data[1] == 6
            assert sink._target_joint_positions == [0.]*7
            return False
        state.q = list(map(math.radians, [3.7, -100.285, -3.85, 122.75, .46, 4.83, 73.84]))
        target = [*state.q, state.width]
        target[1] = math.radians(-99.685)
        send(target, state.stamp, state, recovery_origin=state)
        assert sink._target_joint_positions == target[:7]
        sink._follower_control_step()
        frames = [monitor.recv(.2) for _ in range(7)]
        assert [m.arbitration_id for m in frames] == list(range(0x15a, 0x161))
        wire = int.from_bytes(frames[1].data[:2], "big") * 25 / 65535 - 12.5
        assert abs(wire - target[1]) <= 25 / 65535
        print(f"V112 virtual CAN 0x15B {frames[1].data.hex()} J2 {math.degrees(wire):.3f}°")
        if scenario in ("run", "stale", "silent"):
            path = StartPath()
            settled = np.array(state.q)
            settled[1] = math.radians(-99.662)
            callbacks = []
            def other_callback():
                callbacks.append(True)
                timer.cancel()

            timer = homing_node.create_timer(.01, other_callback)
            gravity_mode = "fresh" if scenario == "run" else scenario
            try:
                path.sweep(settled, path.goal, state.width)
                time.sleep(.26)  # even on a fast host, the cached sample has expired
                measured = read()
                measured.q = settled.tolist()
                next_target = [*(settled + .002 * (path.goal - settled)), measured.width]
                previous_receipt = sink._joint_command_received_at
                if scenario == "run":
                    send(next_target, measured.stamp, measured)
                    deadline = time.monotonic() + .5
                    while sink._target_joint_positions != next_target[:7] and time.monotonic() < deadline:
                        time.sleep(.005)
                    assert sink._target_joint_positions == next_target[:7]
                    assert callbacks
                else:
                    with pytest.raises(ValueError, match="重力补偿反馈"):
                        send(next_target, measured.stamp, measured)
                    assert sink._joint_command_received_at == previous_receipt
                    assert sink._target_joint_positions == target[:7]
            finally:
                gravity_mode = "fresh"
                homing_node.destroy_timer(timer)
        return scenario in ("at_goal_cancel", "run", "topcam")

    monkeypatch.setattr(deploy, "prepare_start", home)
    try:
        for scenario in ("missing_probe_receipt", "cancel_before_M", "leader_active", "homing_error",
                         "pause", "at_goal_cancel", "stale", "silent", "js_wire", "js_watchdog",
                         "policy_js", "timed_js", "direct_mit", "run", "topcam"):
            before_probe = sink._joint_command_received_at
            supervisor = rclpy.create_node("student_test_supervisor")
            # Stale/cached policy data must never become an arm command on switch.
            cached_before_probe = JointState()
            mux.latest_policy = cached_before_probe
            try:
                if scenario == "missing_probe_receipt":
                    with monkeypatch.context() as muted:
                        muted.setattr(sink, "student_receipt_pub", SimpleNamespace(publish=lambda msg: None))
                        with pytest.raises(ValueError, match="未收到 right follower"):
                            deploy.deploy(supervisor)
                    assert sink._joint_command_received_at == before_probe
                elif scenario == "leader_active":
                    supervisor.create_publisher(JointState, mux.teleop_joint_topic, 1)
                    deadline = time.monotonic() + 2
                    while not mux.count_publishers(mux.teleop_joint_topic) and time.monotonic() < deadline:
                        time.sleep(.01)
                    with pytest.raises(ValueError, match="停止 right leader"):
                        deploy.deploy(supervisor)
                elif scenario == "homing_error":
                    with pytest.raises(ValueError, match="simulated fault"):
                        deploy.deploy(supervisor)
                else:
                    deploy.deploy(supervisor, mit=scenario == "direct_mit",
                                  topcam="student" if scenario == "topcam" else None)
            finally:
                supervisor.destroy_node()
            assert mux.selected_source == "teleop"
            assert monitor.recv(0) is None
        assert previews == ["run", "topcam"]
    finally:
        terminal.close()
        os.close(master_fd)
        executor.shutdown()
        worker.join()
        for node in (mux, sink, gravity):
            node.destroy_node()
        monitor.shutdown()
        rclpy.shutdown()


def test_cold_mux_discovery_preserves_runtime_identity_checks(monkeypatch):
    pytest.importorskip("rclpy")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/"scripts"))
    monkeypatch.syspath_prepend(str(root/"dual_arm_teleop/scripts"))
    import student_right_bridge as bridge

    known = SimpleNamespace(node_namespace=bridge.NS, node_name="joint_cmd_mux_node", endpoint_gid=b"mux")
    unknown = SimpleNamespace(node_namespace="_NODE_NAMESPACE_UNKNOWN_", node_name="_NODE_NAME_UNKNOWN_")
    observations = iter([[], [unknown], [known]])
    node = SimpleNamespace(get_publishers_info_by_topic=lambda _: next(observations))
    waits = []
    monkeypatch.setattr(bridge.rclpy, "spin_once", lambda *args, **kw: waits.append(kw))
    assert bridge.mux_identity(node, discovery_timeout=1.) == b"mux".hex()
    assert len(waits) == 2
    for endpoints, timeout in [([known, known], 1.), ([unknown], 0.), ([], 0.)]:
        node.get_publishers_info_by_topic = lambda _, endpoints=endpoints: endpoints
        with pytest.raises(ValueError, match="唯一"):
            bridge.mux_identity(node, discovery_timeout=timeout)
    assert len(waits) == 2


def test_receipt_discovery_waits_for_one_correct_controller(monkeypatch):
    pytest.importorskip("rclpy")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/"scripts"))
    monkeypatch.syspath_prepend(str(root/"dual_arm_teleop/scripts"))
    import student_right_bridge as bridge

    clock = [0.]
    ctrl = SimpleNamespace(node_namespace=bridge.NS, node_name="nero_ctrl_node")
    sub = SimpleNamespace(get_publisher_count=lambda: 1)
    pub = SimpleNamespace(get_subscription_count=lambda: 1)
    node = SimpleNamespace(create_subscription=lambda *args: sub,
                           get_publishers_info_by_topic=lambda _: [] if clock[0] < 2.5 else [ctrl])
    def spin(node, timeout_sec):
        clock[0] += timeout_sec
    monkeypatch.setattr(bridge, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(bridge.rclpy, "spin_once", spin)
    receipt = bridge.FollowerReceipt(node, "test")
    receipt.wait_ready(pub, timeout=4.)
    assert 2.5 <= clock[0] < 4.
    node.get_publishers_info_by_topic = lambda _: [ctrl, ctrl]
    with pytest.raises(ValueError, match="回执端点未就绪"):
        receipt.wait_ready(pub, timeout=0.)
