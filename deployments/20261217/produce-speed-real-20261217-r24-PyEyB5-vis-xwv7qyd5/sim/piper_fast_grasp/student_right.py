"""Supervised physical deployment of the cube Student on Brian's right NERO."""
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import sys
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import select
import subprocess
import tempfile
import threading
import time

# Load torch before RealSense and OpenCV initialize their native libraries.
from .gpu_policy import load_actor

import cv2
import mujoco
import numpy as np
import pyrealsense2 as rs
from live_preview import DEFAULT_MESH, Tracker
from black_cube import BlackCubeSearch, depth_support
from workspace_overlay import CALIBRATION, TrainingWorkspace
from can_by_serial import resolve_can
from student_feedback import LiveFeedback
from .student_guard import StudentGuard
from .student_trial import BATCH_SIZE, PERIOD, StudentTrial
from .measured_control import HOLD_SECONDS, LIFT_HEIGHT, measured_waypoint

from .env import VerticalLift20Env
from .foundation_pose import CUBE_SYMMETRIES, policy_pose
from .model import D435_CUBE
from .mit_tracking import CameraFeedback, check_tracking, predict_seed
from .cube_visibility import gripper_occlusion, surrounding_support

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "outputs/pose_student/open_first_followup/student.pt"
CAL = ROOT / "config/student_right_gripper.json"
WINDOW = "Brian | Right Student"


class Controller(StudentGuard):
    def __init__(self, checkpoint=CHECKPOINT):
        self.actor = load_actor(checkpoint).eval()
        self.timed = getattr(self.actor, "simulation_profile", None) == "SpatialCubeEnv"
        if self.timed:
            self.profile = CHECKPOINT.parent.name if Path(checkpoint).resolve() == CHECKPOINT.resolve() else "under2s_spatial_03"
            from .deadline_env import SpatialCubeEnv
            self.env = SpatialCubeEnv()
        else:
            if Path(checkpoint) == CHECKPOINT:
                raise ValueError("部署权重缺少 SpatialCubeEnv 训练标记")
            self.env = VerticalLift20Env(scene=D435_CUBE)
        self.policy_holds = self.timed or getattr(self.actor, "lift_goal", None) == (LIFT_HEIGHT, HOLD_SECONDS)
        self.cal = json.loads(CAL.read_text())

    def predict(self, state, pose, *, previous_opening=None):
        onset, loaded = self.cal["onset_effort_N"], self.cal["loaded_effort_N"]
        force = self.cal["simulated_amplitude"] * np.clip((onset-state.effort)/(onset-loaded), 0, 1)
        half = state.width/2
        obs = np.asarray([*pose, *state.q, *state.qd, half, -half, -force, force], dtype=np.float32)
        if obs.shape != (25,) or not np.isfinite(obs).all():
            raise ValueError("Student 观测无效")
        env = self.env
        if self.timed:
            from .deadline_env import spatial_observation
            data = env.data
            data.qpos[env.qa] = state.q
            data.qvel[env.dofs] = state.qd
            data.qpos[env.fingers] = [half, -half]
            data.joint("box_free").qpos[:] = pose
            mujoco.mj_forward(env.model, data)
            obs = spatial_observation(env, obs)
        action = self.actor.predict(obs)[0]
        if action.shape != (5,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError("Student 动作无效")
        ref = env.reference
        ref.joint("box_free").qpos[:] = pose
        if self.timed:
            tip = env.data.site_xpos[env.tip].copy()
            velocity, opening = env.ik_velocity(action.astype(float))
            # move_js takes joint positions. The MuJoCo actuator adds KD/KP
            # compensation to this same velocity inside its own servo.
            # Respect the simulated servo's saturation, with a 0.1 degree
            # interior margin so numerical tracking error cannot command a stop.
            q = np.asarray(state.q)
            lead = PERIOD + env.servo_lead*env.velocity_feedforward
            lo, hi = env.limits
            margin = np.deg2rad(.1)
            servo_goal = np.clip(q + lead*velocity, lo+margin, hi-margin)
            q_next = np.clip(q + PERIOD*(servo_goal-q)/lead, lo, hi)
            # The training plant slews each finger at 80 mm/s from its setpoint.
            start_width = state.width if previous_opening is None else previous_opening
            width = start_width + np.clip(opening-start_width, -.16*PERIOD, .16*PERIOD)
            target = np.r_[q_next, width]
        else:
            target, tip = measured_waypoint(env, action, np.asarray(state.q), state.width)
        q, width = target[:7], target[7]
        ref.qpos[env.qa] = q
        ref.qpos[env.fingers] = [width/2, -width/2]
        mujoco.mj_forward(env.model, ref)
        return action, target, np.stack((tip, ref.site_xpos[env.tip]))

@contextmanager
def command_pipe():
    p = subprocess.Popen([ROOT/"scripts/student_right", "bridge"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, bufsize=1)
    def reply(timeout):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            if not select.select([p.stdout], [], [], max(0., deadline-time.monotonic()))[0]:
                break
            line = p.stdout.readline()
            if not line:
                break
            line = line.strip()
            if line == "READY" or line.startswith("{"):
                return line
            print(line, flush=True)
        raise RuntimeError("策略指令桥未确认，检查终端和 follower 模式反馈")

    try:
        if reply(8) != "READY":
            raise RuntimeError("策略指令桥未就绪")
        def request(op, *, stopped=None, **fields):
            p.stdin.write(json.dumps(dict(op=op, **fields), allow_nan=False)+"\n")
            p.stdin.flush()
            response = json.loads(reply(5. if stopped else .8))
            while response.get("homing"):
                decision = "stop" if stopped is None or stopped() else "continue"
                p.stdin.write(json.dumps(dict(op=decision))+"\n")
                p.stdin.flush()
                response = json.loads(reply(5.))
            if not response["ok"]:
                raise RuntimeError(response.get("reason", "策略请求未确认"))
            return response["result"]
        yield request
    finally:
        p.stdin.close()
        try:
            p.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        p.stdout.close()
        if p.returncode:
            raise RuntimeError("策略指令桥已退出，MIT 保持状态需核实")


@dataclass
class TrackedFrame:
    number: int
    stamp: float
    image: np.ndarray
    depth: np.ndarray
    pose: np.ndarray | None = None
    transform: np.ndarray | None = None
    error: str = ""
    registration: int = 0
    bounds: np.ndarray | None = None
    predicted_shift: np.ndarray | None = None
    occluded: bool = False
    occlusion_tip: np.ndarray | None = None
    depth_source: str = "center"


def track_frame(tracker, frame, K, transform, previous, last_tip, feedback):
    """Use jaw motion to seed tracking. Only validated RGB-D updates the measured pose."""
    tip = displacement = None
    if feedback is not None:
        tip, width = feedback.at(frame.stamp)
        seed, displacement = predict_seed(tracker.est.pose_last, transform[:3, :3], last_tip, tip, width)
        tracker.est.pose_last = seed
    try:
        T = tracker.estimate_pose(frame.image, frame.depth, K)
        try:
            depth_support(T, frame.depth, K)
        except ValueError:
            if not surrounding_support(T[:3, 3], frame.depth, K):
                raise
            frame.depth_source = "surrounding"
    except ValueError:
        # Keep rejected estimates out of the tracker and the measured pose stream.
        # Use the same 35-45 mm closed-jaw lift prior as FoundationPose.
        # This projection only locates the depth patch, never a measured pose.
        expected = previous[:3] if displacement is None else previous[:3]+displacement
        frame.occluded = gripper_occlusion(expected, tip, transform, frame.depth, K)
        if frame.occluded and (last_tip is None or
                np.linalg.norm(tip-previous[:3]) < np.linalg.norm(last_tip-previous[:3])):
            # The jaw may finish descending entirely behind the occluder.
            # Use its closest approach as the reference for subsequent lift.
            frame.occlusion_tip = tip.copy()
        frame.depth_source = "occluded" if frame.occluded else "rejected"
        raise
    # A depth-supported but conflicting location is not a missing measurement.
    pose = policy_pose(T, transform, previous[3:], CUBE_SYMMETRIES)
    check_tracking(pose, previous, displacement)
    frame.transform, frame.pose, frame.bounds = T, pose, tracker.bounds
    frame.predicted_shift = displacement
    return pose, tip


class Vision:
    def __init__(self, pipeline, scale, K, area, temp, *, check_mask=None, inputs_only=False, retry_tracking=False,
                 rectify=None, camera_feedback=None, tracker=None):
        self.pipeline, self.scale, self.K, self.area, self.temp = pipeline, scale, K, area, temp
        self.frame = self.error = None
        self.registering_since = None
        self.check_mask, self.inputs_only = check_mask, inputs_only
        self.retry_tracking = retry_tracking
        self.rectify = rectify
        self.camera_feedback = camera_feedback
        self.tracker = tracker
        self.closed = threading.Event()
        self.reacquire = threading.Event()

    def __enter__(self):
        self.thread = threading.Thread(target=self.listen, name="student-vision", daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.closed.set()
        self.thread.join()

    def listen(self):
        tracker, previous = self.tracker, None
        validated_seed = last_tip = clock_source = None
        number = registration = 0
        try:
            search = BlackCubeSearch(self.area, self.K)
            align = rs.align(rs.stream.color)
            while not self.closed.is_set():
                frames = self.pipeline.wait_for_frames(1000)
                color = frames.get_color_frame()
                # Global timestamps are mapped to host time by librealsense. Never
                # subtract a device-clock timestamp directly from host wall time.
                if (self.camera_feedback is not None
                        and color.get_frame_timestamp_domain() == rs.timestamp_domain.global_time):
                    timestamp, source = color.get_timestamp(), "global_time"
                else:
                    timestamp = color.get_frame_metadata(rs.frame_metadata_value.time_of_arrival)
                    source = "time_of_arrival"
                stamp = time.monotonic()-(time.time()-timestamp/1000)
                if self.reacquire.is_set():
                    # The worker owns all tracking state. Discard even a valid
                    # pose from the previous lift, keeping the GPU model warm.
                    previous = validated_seed = last_tip = self.frame = None
                    search = BlackCubeSearch(self.area, self.K)
                    self.reacquire.clear()
                    continue
                if self.camera_feedback is not None and source != clock_source:
                    print(f"TopCam 时间源 {source}，逐路插值 CAN 反馈", flush=True)
                    clock_source = source
                aligned = align.process(frames)
                image = np.asanyarray(aligned.get_color_frame().get_data()).copy()
                depth = np.asanyarray(aligned.get_depth_frame().get_data()).astype(np.float32)*self.scale
                if self.rectify is not None:
                    image, depth = self.rectify(image, depth)
                number += 1
                frame = TrackedFrame(number, stamp, image, depth, registration=registration)
                if not self.inputs_only and number >= 15:
                    try:
                        if previous is None:
                            if self.check_mask:
                                mask = cv2.imread(str(self.check_mask), cv2.IMREAD_GRAYSCALE)
                                if mask is None or mask.shape != depth.shape:
                                    raise ValueError("检查用轮廓图无效")
                                mask = mask > 0
                            else:
                                mask = search.find(image, depth)
                            if mask is not None:
                                self.registering_since = time.monotonic()
                                self.frame = frame
                                try:
                                    tracker = tracker or Tracker(DEFAULT_MESH, self.temp, tracking_iterations=1)
                                    logging.disable(logging.INFO)
                                    start = time.monotonic()
                                    T = tracker.estimate_pose(image, depth, self.K, mask)
                                    print(f"FoundationPose 配准 {time.monotonic()-start:.2f} s", flush=True)
                                finally:
                                    self.registering_since = None
                                if not self.check_mask:
                                    search.verify(T, mask, depth)
                                previous = policy_pose(T, self.area.base_from_camera, None, CUBE_SYMMETRIES)
                                registration += 1
                                # Only publish a pose after tracking a subsequent RGB-D frame.
                        else:
                            previous, last_tip = track_frame(tracker, frame, self.K, self.area.base_from_camera,
                                                             previous, last_tip, self.camera_feedback)
                            if self.retry_tracking:
                                # FoundationPose replaces pose_last on every attempt, even
                                # when the subsequent depth/jump checks reject that estimate.
                                validated_seed = tracker.est.pose_last
                    except ValueError as exc:
                        if self.check_mask:
                            raise
                        frame.error = str(exc)
                        if not frame.occluded:
                            frame.depth_source = "rejected"
                        if validated_seed is not None:
                            tracker.est.pose_last = validated_seed
                            if frame.occlusion_tip is not None:
                                last_tip = frame.occlusion_tip
                        else:
                            previous = last_tip = validated_seed = None
                self.frame = frame
        except Exception as exc:
            self.error = exc


def return_to_start(trial, window, vision):
    window.can_return = False
    trial.mode = "done"
    shown = None

    def stopped():
        nonlocal shown
        if window.key() in (ord("s"), ord("S"), ord("q"), ord("Q")) or vision.error:
            return True
        frame = vision.frame
        if frame is not None and frame is not shown:
            shown = frame
            image = frame.image.copy()
            cv2.putText(image, "Opening / returning home | S: stop", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, .56, (0, 255, 255), 2)
            window.image = image
        return False

    if not trial.rpc("return_home", stopped=stopped):
        trial.status = "Return stopped | see terminal"
        return trial
    trial.ctrl.progress = None
    vision.reacquire.set()
    print("回位完成，重新定位黑块。等待 READY 后按 G 或 N 开始下一轮。", flush=True)
    return StudentTrial(trial.ctrl, trial.area, trial.rpc)


def run(check_mask=None, *, after_homing=False, mit=False, topcam=None, window=None, tracker=None):
    binding = os.environ["NERO_RIGHT_FOLLOWER_CAN"]
    if not binding.startswith("serial:"):
        raise ValueError("右从臂需要 USB 序列号绑定")
    if check_mask is None and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        raise ValueError("请在图形桌面的终端运行 tui，以便查看跟踪和控制部署")
    interface = resolve_can(binding[7:])
    camera = None
    if topcam:
        from .topcam_deploy import SERIAL
        serial = SERIAL
        checkpoint, ctrl, camera = topcam
        mit = True
    else:
        serial = json.loads(CALIBRATION.read_text())["camera"]["serial"]
    if mit and not topcam:
        from . import mit_student
        checkpoint = mit_student.CHECKPOINT
        ctrl = mit_student.MitStudent(mit_student.load(checkpoint))
    elif not mit:
        checkpoint = CHECKPOINT
        ctrl = Controller()
    print(f"右从臂 {binding} → {interface}，D435i {serial}", flush=True)
    print(f"Student 权重 {checkpoint.relative_to(ROOT)}", flush=True)
    label = "TopCam J · V7 PPO + Legion 估力 · 遮挡保持" if topcam else ("MIT 辨识版" if mit else "JS 先张爪版")
    hz = ctrl.control_hz if mit else round(1/PERIOD)
    controls = (f"READY 后 N 走 {BATCH_SIZE} 步，G 连续，S 用 MIT 保持末条七轴和开度目标，Q 退出。"
                if after_homing else "只读预览，Q 退出。")
    if topcam and after_homing:
        controls += "结束或暂停后 R 原地释放方块、张至 100 mm 再回起姿，回位中按 S 停止。"
    print(f"自动跟踪黄框内的黑块，{label} Student 按 {hz} Hz 从实测关节做 IK。{controls}", flush=True)
    pipeline, config = rs.pipeline(), rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    with ExitStack() as stack:
        profile = pipeline.start(config)
        stack.callback(pipeline.stop)
        if not check_mask and window is None:
            cv2.namedWindow(WINDOW)
            stack.callback(cv2.destroyAllWindows)
        temp = stack.enter_context(tempfile.TemporaryDirectory(prefix="brian-student-"))
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().intrinsics
        if camera is not None:
            if (profile.get_device().get_info(rs.camera_info.serial_number) != serial
                    or (intr.width, intr.height) != (640, 480)):
                raise ValueError("实际 TopCam 序列号或分辨率不匹配")
            K, area = camera.K, camera.area
        else:
            area = TrainingWorkspace.from_camera(serial, intr)
            if area is None:
                raise ValueError("缺少匹配当前相机的右臂标定")
            K = np.float32([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        camera_feedback = None
        if camera is not None:
            from student_feedback import JointTimeline
            timeline = JointTimeline()
            feedback = stack.enter_context(LiveFeedback(interface, js_percent=100, timeline=timeline))
            camera_feedback = CameraFeedback(ctrl.env, timeline)
        else:
            feedback = stack.enter_context(LiveFeedback(interface, js_percent=100 if ctrl.timed else 3))
        vision = stack.enter_context(Vision(pipeline, scale, K, area, temp, check_mask=check_mask,
                                            rectify=camera.rectify if camera is not None else None,
                                            camera_feedback=camera_feedback,
                                            retry_tracking=after_homing, tracker=tracker))
        trial = None
        registration = 0
        last_msg = ""
        last_report = 0.
        deadline = time.monotonic()
        while True:
            time.sleep(max(0., deadline-time.monotonic()))
            now = time.monotonic()
            deadline = now+1./hz  # A late cycle must never trigger a catch-up burst.
            key = window.key() if window is not None else (-1 if check_mask else cv2.waitKey(1) & 255)
            if ord("A") <= key <= ord("Z"):
                key += 32
            if not check_mask and (key in (27, ord("q")) or
                                   (window is None and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1)):
                return
            if key == ord("s") and trial and trial.mode in ("run", "step", "verify"):
                if trial.mode == "verify" and not feedback.read().ready:
                    raise RuntimeError("暂停时未确认 MIT 保持")
                trial.stop("Paused | MIT confirmed", terminal=trial.mode == "verify", keep_target=True)
                print(trial.status, flush=True)
                continue
            if vision.error:
                raise RuntimeError(f"RGB-D 采集或跟踪中断：{vision.error}")
            if key == ord("r") and topcam and after_homing and window.can_return:
                trial = return_to_start(trial, window, vision)
                continue
            if vision.reacquire.is_set():
                continue
            frame = vision.frame
            if frame is None:
                continue
            if trial and trial.mode in ("step", "run", "verify") and frame.registration != registration:
                trial.stop("Tracking changed | trial ended", terminal=True)
            registration = frame.registration
            vis = frame.image.copy()
            if frame.predicted_shift is not None:
                cv2.putText(vis, f"FP prior {1000*np.linalg.norm(frame.predicted_shift):.1f} mm",
                            (445, 92), cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 255, 255), 1)
            label = "Auto: looking for black cube"
            reason = frame.error
            area.draw(vis, frame.transform[:3, 3] if frame.transform is not None else None)
            active = trial and trial.mode in ("step", "run", "verify")
            cached_idle = trial and trial.mode == "idle" and trial.last_cube_pose is not None
            if frame.pose is None and not (active or cached_idle):
                if trial and trial.mode == "done":
                    label = trial.status
                if reason and check_mask:
                    raise ValueError(reason)
            else:
                if frame.pose is not None:
                    from Utils import draw_posed_3d_box
                    vis = draw_posed_3d_box(K, img=vis, ob_in_cam=frame.transform,
                                            bbox=frame.bounds)
                if trial is None and not check_mask and after_homing:
                    trial = StudentTrial(ctrl, area, stack.enter_context(command_pipe()))
                    continue
                try:
                    state = feedback.read()
                    checked_at = time.monotonic()
                    cv2.putText(vis, f"Age   RGB-D {(checked_at-frame.stamp)*1000:.0f} ms"
                                     f"   CAN {(checked_at-state.stamp)*1000:.0f} ms",
                                (10, 92), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1)
                    if not trial or trial.mode not in ("step", "run"):
                        StudentTrial.check_age(state, frame.stamp)
                    result = None
                    if check_mask:
                        action, target, tips = ctrl.predict(state, frame.pose)
                        if mit:
                            ctrl.check(state, frame.pose, target, tips, area, None)
                        else:
                            ctrl.check_segment(state, frame.pose, target, area, None)
                        print("只读检查", dict(q_deg=np.degrees(state.q).tolist(), cube_m=frame.pose[:3].tolist(),
                                            action=action.tolist(), target=target.tolist()), flush=True)
                        return
                    if trial:
                        if trial.mode == "idle" and frame.pose is not None:
                            trial.last_cube_pose, trial.last_cube_stamp = frame.pose.copy(), frame.stamp
                        if key in (ord("n"), ord("g")) and trial.mode == "idle":
                            trial.start("step" if key == ord("n") else "run", state, frame.pose, frame.stamp)
                        elif trial.mode in ("step", "run", "verify"):
                            result = trial.tick(state, frame.pose, frame.stamp, depth_source=frame.depth_source)
                        label = trial.status
                        if frame.pose is None and trial.mode in ("idle", "step", "run"):
                            source = "OCCLUDED" if frame.occluded and result is not None else "LAST SEEN"
                            label = f"{source} {checked_at-trial.last_cube_stamp:.2f} s | {label}"
                            if source == "OCCLUDED":
                                reason = ""
                        elif frame.depth_source == "surrounding":
                            label = "PARTIAL | " + label
                        if trial.mode == "idle" and state.ready and frame.pose is not None:
                            result = ctrl.predict(state, frame.pose)
                            ctrl.check(state, frame.pose, result[1], result[2], area, trial.anchor)
                            label = "READY | " + label
                    elif not after_homing:
                        result = ctrl.predict(state, frame.pose)
                        ctrl.check(state, frame.pose, result[1], result[2], area, None)
                        label = "PREVIEW | read only" if topcam else "PREVIEW | use TUI M + RUN to deploy"
                    if result is not None:
                        action, target, tips = result
                        cube = frame.pose if frame.pose is not None else trial.last_cube_pose
                        offset = (tips[0] - cube[:3]) * 1000
                        cv2.putText(vis, f"Jaw to cube: XY {np.linalg.norm(offset[:2]):.0f} mm"
                                         f"   Z {offset[2]:+.0f} mm",
                                    (10, 114), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1)
                        cv2.putText(vis, f"Grip policy {50*(action[4]+1):.1f} mm   measured {state.width*1000:.1f} mm",
                                    (10, 135), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1)
                        camera = np.linalg.solve(area.base_from_camera, np.c_[tips, np.ones(2)].T)[:3]
                        pixels = K @ camera
                        if np.all(pixels[2] > 0):
                            start, end = np.rint((pixels[:2]/pixels[2]).T).astype(int)
                            cv2.arrowedLine(vis, tuple(start), tuple(end), (255, 220, 70), 2)
                        cv2.putText(vis, "command  "+"  ".join(f"{v:+.2f}" for v in action),
                                    (10, 48), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1)
                    cv2.putText(vis, "J1-7 deg  "+"  ".join(f"{v:.1f}" for v in np.degrees(state.q)),
                                (10, 70), cv2.FONT_HERSHEY_SIMPLEX, .48, (255,255,255), 1)
                except ValueError as exc:
                    if check_mask:
                        raise
                    reason = str(exc)
                    if trial and trial.mode in ("step", "run", "verify"):
                        trial.stop(reason, terminal=True)
                    label = "BLOCKED | see terminal"
            transient_age = "时间戳超出范围（" in reason
            if reason and reason != last_msg and (not transient_age or now-last_report >= 1.):
                print(reason, flush=True)
                last_report, last_msg = now, reason
            elif not reason:
                last_msg = ""
            if not check_mask:
                registering = vision.registering_since
                if registering is not None and not active and frame.pose is None:
                    label = f"FoundationPose registering | {max(0., now-registering):.1f} s"
                tag = "V7-J YIELD" if ctrl.yielding else "V7-J"
                cv2.putText(vis, tag+" | "+label, (10,22), cv2.FONT_HERSHEY_SIMPLEX, .56, (0,255,255), 2)
                if topcam and after_homing:
                    window.can_return = bool(trial and trial.anchor is not None and trial.mode in ("idle", "done"))
                    if window.can_return:
                        cv2.putText(vis, "R: release here + return home", (10, 465),
                                    cv2.FONT_HERSHEY_SIMPLEX, .56, (0, 255, 255), 2)
                if window is None:
                    cv2.imshow(WINDOW, vis)
                else:
                    window.image = vis


@contextmanager
def quiet_preload():
    """Save Python and native startup logs until success, before any UI threads."""
    sys.stdout.flush()
    sys.stderr.flush()
    with tempfile.TemporaryFile() as log:
        try:
            with ExitStack() as restore:
                for fd in (1, 2):
                    saved = os.dup(fd)
                    restore.callback(os.close, saved)
                    restore.callback(os.dup2, saved, fd)
                    os.dup2(log.fileno(), fd)
                try:
                    yield
                finally:
                    sys.stdout.flush()
                    sys.stderr.flush()
        except Exception:
            log.seek(0)
            print(log.read().decode(errors="replace"), file=sys.stderr, flush=True)
            raise


def run_topcam(policy, *, offline=False, after_homing=False, wait_run=False):
    from . import topcam_deploy
    if after_homing and (offline or os.environ.get("BRIAN_STUDENT_TOPCAM") != policy
                         or not os.environ.get("BRIAN_STUDENT_MUX_ID")):
        raise ValueError("TopCam 策略与本次回位会话不一致")
    if policy != "centered":
        raise ValueError("实验抓取仅支持居中工作区")
    from . import legion_live
    if wait_run and (offline or not after_homing):
        raise ValueError("预加载只用于 J 的回位会话")
    with ExitStack() as stack:
        tracker = None
        started = time.monotonic()
        # Avoid printing model diagnostics over the M and RUN prompts.
        with quiet_preload() if wait_run else nullcontext():
            bundle = legion_live.load(*topcam_deploy.load(policy, DEFAULT_MESH))
            checkpoint, ctrl, camera = bundle
            print(f"TopCam {policy}  {checkpoint.relative_to(ROOT)}  FoundationPose + 夹爪位移预测", flush=True)
            topcam_deploy.offline_check(ctrl, camera)
            if offline:
                return
            if wait_run:
                temp = stack.enter_context(tempfile.TemporaryDirectory(prefix="brian-fp-"))
                tracker = Tracker(DEFAULT_MESH, temp, tracking_iterations=1)
                logging.disable(logging.INFO)
        if wait_run:
            elapsed = time.monotonic()-started
            if sys.stdin.buffer.readline() != b"RUN\n":
                return
            print(f"FoundationPose 与策略已加载（导入后 {elapsed:.2f} s），启动相机。", flush=True)
        if not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
            raise ValueError("请在图形桌面的终端运行 TopCam")
        preview_window(bundle, after_homing, tracker)


def preview_window(bundle, after_homing, tracker):
    from . import topcam_deploy
    window = topcam_deploy.Window()
    try:
        window.run(WINDOW, lambda: run(after_homing=after_homing, topcam=bundle, window=window, tracker=tracker))
    except Exception:
        # The bridge MCAP only sees a disconnect if the preview worker fails.
        # Save the original exception after the worker has released its resources.
        import traceback
        try:
            folder = ROOT/"runs"/"preview_errors"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder/f"{time.time_ns()}.log"
            with path.open("x") as log:
                traceback.print_exc(file=log)
            print(f"预览报错详情 {path}", flush=True)
        except OSError:
            traceback.print_exc()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-mask", type=Path, help="只读检查：用指定轮廓初始化，打印一帧动作后退出")
    parser.add_argument("--after-homing", action="store_true", help="目标跟踪就绪后自动连接本次部署驱动")
    parser.add_argument("--mit-sysid", action="store_true", help="使用单独训练的 MIT Student")
    parser.add_argument("--topcam", choices=("student", "centered", "wide", "04", "06"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--wait-run", action="store_true", help=argparse.SUPPRESS)
    try:
        args = parser.parse_args()
        if args.wait_run and not args.topcam:
            parser.error("--wait-run requires --topcam")
        if args.topcam:
            if args.mit_sysid or args.check_mask:
                parser.error("--topcam 不与旧场景参数混用")
            run_topcam(args.topcam, offline=args.offline, after_homing=args.after_homing, wait_run=args.wait_run)
        elif args.offline:
            parser.error("--offline 需要 --topcam")
        else:
            run(args.check_mask, after_homing=args.after_homing, mit=args.mit_sysid)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        sys.exit(f"Student 部署：{exc}")
