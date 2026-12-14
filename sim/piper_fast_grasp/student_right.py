"""Supervised physical deployment of the cube Student on Brian's right NERO."""
import argparse
from contextlib import ExitStack, contextmanager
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
from .student_trial import BATCH_SIZE, PERIOD, StudentTrial
from .measured_control import HOLD_SECONDS, LIFT_HEIGHT, measured_waypoint

from .env import VerticalLift20Env
from .foundation_pose import CUBE_SYMMETRIES, policy_pose
from .model import D435_CUBE

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "outputs/pose_student/open_first_followup/student.pt"
CAL = ROOT / "config/student_right_gripper.json"
WINDOW = "Brian | Right Student"


class Controller:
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

    def check(self, state, pose, target, tips, area, anchor):
        for tip in np.atleast_2d(tips):
            lateral = np.linalg.norm(tip[:2] - pose[:2])
            height = tip[2] - pose[2]
            if lateral > .025 and height < .035:
                raise ValueError(f"下探偏离方块，横向差 {lateral*1000:.0f} mm，"
                                 f"夹爪高出方块中心 {height*1000:.0f} mm")
        q = np.array(state.q)
        if anchor is None:
            errors = abs(q - self.env.start_joints)
            if max(errors) > .18:
                j = int(errors.argmax())
                raise ValueError(f"请重新从 tui → 5 移动到训练起始姿态。J{j+1} 实测 {np.degrees(q[j]):.1f}°，目标 {np.degrees(self.env.start_joints[j]):.1f}°")
            if not .060 <= state.width <= .100:
                raise ValueError("起始夹爪开度须为 60–100 mm（训练值 76 mm）")
            if np.any(abs(pose[:2]-area.center[:2]) > area.half_span) or abs(pose[2]-area.center[2]) > .018:
                raise ValueError("请把方块放在桌面黄框中")
        else:
            ceiling = (LIFT_HEIGHT if self.policy_holds else .020) + .045
            if np.linalg.norm(pose[:2]-anchor[:2]) > .045 or not -.018 <= pose[2]-anchor[2] <= ceiling:
                raise ValueError(f"已到本次方块位移边界（横向 45 mm，抬升 {ceiling*1000:.0f} mm）")
        lo, hi = self.env.limits
        if np.any(np.minimum(q, target[:7]) < lo) or np.any(np.maximum(q, target[:7]) > hi):
            raise ValueError("关节超出模型限位")
        for contact in self.env.reference.contact:
            pair = {contact.geom1, contact.geom2}
            if self.env.table in pair and self.env.box not in pair:
                raise ValueError("预计机器人几何体接触桌面")
        if max(map(abs, state.qd)) > (self.env.joint_speed if self.timed else .55):
            raise ValueError("关节速度过高")

    def check_segment(self, state, pose, target, area, anchor):
        env = self.env
        ref = env.reference
        start = np.r_[state.q, state.width]
        ref.joint("box_free").qpos[:] = pose
        tips = []
        count = max(1, int(np.ceil(max(abs(target-start))/.005)))
        for t in np.linspace(0, 1, count+1):
            point = start+t*(target-start)
            ref.qpos[env.qa] = point[:7]
            ref.qpos[env.fingers] = [point[7]/2, -point[7]/2]
            mujoco.mj_forward(env.model, ref)
            tip = ref.site_xpos[env.tip].copy()
            self.check(state, pose, point, tip, area, anchor)
            for c in ref.contact:
                if env.box in (c.geom1, c.geom2):
                    other = c.geom2 if c.geom1 == env.box else c.geom1
                    if other not in (env.table, *env.pads):
                        raise ValueError("预计机械臂非指面部位接触方块")
            tips.append(tip)
        return np.stack((tips[0], tips[-1]))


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
        def request(op, **fields):
            p.stdin.write(json.dumps(dict(op=op, **fields), allow_nan=False)+"\n")
            p.stdin.flush()
            response = json.loads(reply(.8))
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


class Vision:
    def __init__(self, pipeline, scale, K, area, temp, *, check_mask=None, inputs_only=False, retry_tracking=False):
        self.pipeline, self.scale, self.K, self.area, self.temp = pipeline, scale, K, area, temp
        self.frame = self.error = None
        self.check_mask, self.inputs_only = check_mask, inputs_only
        self.retry_tracking = retry_tracking
        self.closed = threading.Event()

    def __enter__(self):
        self.thread = threading.Thread(target=self.listen, name="student-vision", daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.closed.set()
        self.thread.join()

    def listen(self):
        tracker = previous = None
        validated_seed = None
        number = registration = 0
        try:
            search = BlackCubeSearch(self.area, self.K)
            align = rs.align(rs.stream.color)
            while not self.closed.is_set():
                frames = self.pipeline.wait_for_frames(1000)
                color = frames.get_color_frame()
                arrival = color.get_frame_metadata(rs.frame_metadata_value.time_of_arrival)/1000
                stamp = time.monotonic()-(time.time()-arrival)
                aligned = align.process(frames)
                image = np.asanyarray(aligned.get_color_frame().get_data()).copy()
                depth = np.asanyarray(aligned.get_depth_frame().get_data()).astype(np.float32)*self.scale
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
                                self.frame = frame
                                tracker = tracker or Tracker(DEFAULT_MESH, self.temp, tracking_iterations=1)
                                logging.disable(logging.INFO)
                                T = tracker.estimate_pose(image, depth, self.K, mask)
                                if not self.check_mask:
                                    search.verify(T, mask, depth)
                                previous = policy_pose(T, self.area.base_from_camera, None, CUBE_SYMMETRIES)
                                registration += 1
                                # Only publish a pose after tracking a subsequent RGB-D frame.
                        else:
                            T = tracker.estimate_pose(image, depth, self.K)
                            depth_support(T, depth, self.K)
                            pose = policy_pose(T, self.area.base_from_camera, previous[3:], CUBE_SYMMETRIES)
                            if np.linalg.norm(pose[:3]-previous[:3]) > .035:
                                raise ValueError("方块跟踪发生跳变")
                            frame.transform, frame.pose, frame.bounds = T, pose, tracker.bounds
                            previous = pose
                            if self.retry_tracking:
                                # FoundationPose replaces pose_last on every attempt, even
                                # when the subsequent depth/jump checks reject that estimate.
                                validated_seed = tracker.est.pose_last
                    except ValueError as exc:
                        if self.check_mask:
                            raise
                        frame.error = str(exc)
                        if validated_seed is not None:
                            tracker.est.pose_last = validated_seed
                        else:
                            previous = validated_seed = None
                self.frame = frame
        except Exception as exc:
            self.error = exc


def run(check_mask=None, *, after_homing=False):
    binding = os.environ["NERO_RIGHT_FOLLOWER_CAN"]
    if not binding.startswith("serial:"):
        raise ValueError("右从臂需要 USB 序列号绑定")
    if check_mask is None and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        raise ValueError("请在图形桌面的终端运行 tui，以便查看跟踪和控制部署")
    interface = resolve_can(binding[7:])
    serial = json.loads(CALIBRATION.read_text())["camera"]["serial"]
    ctrl = Controller()
    print(f"右从臂 {binding} → {interface}，D435i {serial}", flush=True)
    print(f"Student 权重 {CHECKPOINT.relative_to(ROOT)}", flush=True)
    print(f"自动跟踪黄框内的黑块，先张爪版 Student 按 50 Hz 从实测关节做 IK。READY 后 N 走 {BATCH_SIZE} 步，G 连续，S 切回 MIT 并保持末条七轴和开度目标，Q 退出。", flush=True)
    pipeline, config = rs.pipeline(), rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    with ExitStack() as stack:
        profile = pipeline.start(config)
        stack.callback(pipeline.stop)
        if not check_mask:
            cv2.namedWindow(WINDOW)
            stack.callback(cv2.destroyAllWindows)
        temp = stack.enter_context(tempfile.TemporaryDirectory(prefix="brian-student-"))
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().intrinsics
        area = TrainingWorkspace.from_camera(serial, intr)
        if area is None:
            raise ValueError("缺少匹配当前相机的右臂标定")
        K = np.float32([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        vision = stack.enter_context(Vision(pipeline, scale, K, area, temp, check_mask=check_mask,
                                            retry_tracking=after_homing))
        feedback = stack.enter_context(LiveFeedback(interface, js_percent=100 if ctrl.timed else 3))
        trial = None
        registration = 0
        last_msg = ""
        last_report = 0.
        deadline = time.monotonic()
        while True:
            time.sleep(max(0., deadline-time.monotonic()))
            now = time.monotonic()
            deadline = now+PERIOD  # A late cycle must never trigger a catch-up burst.
            key = -1 if check_mask else cv2.waitKey(1) & 255
            if ord("A") <= key <= ord("Z"):
                key += 32
            if not check_mask and (key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1):
                return
            if key == ord("s") and trial and trial.mode in ("run", "step", "verify"):
                if trial.mode == "verify" and not feedback.read().ready:
                    raise RuntimeError("暂停时未确认 MIT 保持")
                trial.stop("Paused | MIT confirmed", terminal=trial.mode == "verify", keep_target=True)
                print(trial.status, flush=True)
                continue
            if vision.error:
                raise RuntimeError(f"RGB-D 采集或跟踪中断：{vision.error}")
            frame = vision.frame
            if frame is None:
                continue
            if trial and trial.mode in ("step", "run", "verify") and frame.registration != registration:
                trial.stop("Tracking changed | trial ended", terminal=True)
            registration = frame.registration
            vis = frame.image.copy()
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
                            result = trial.tick(state, frame.pose, frame.stamp)
                        label = trial.status
                        if frame.pose is None and trial.mode in ("idle", "step", "run"):
                            label = f"LAST SEEN {checked_at-trial.last_cube_stamp:.2f} s | {label}"
                        if trial.mode == "idle" and state.ready and frame.pose is not None:
                            result = ctrl.predict(state, frame.pose)
                            ctrl.check(state, frame.pose, result[1], result[2], area, trial.anchor)
                            label = "READY | " + label
                    elif not after_homing:
                        result = ctrl.predict(state, frame.pose)
                        ctrl.check(state, frame.pose, result[1], result[2], area, None)
                        label = "PREVIEW | use TUI M + RUN to deploy"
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
                cv2.putText(vis, label, (10,22), cv2.FONT_HERSHEY_SIMPLEX, .56, (0,255,255), 2)
                cv2.imshow(WINDOW, vis)


if __name__ == "__main__":
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-mask", type=Path, help="只读检查：用指定轮廓初始化，打印一帧动作后退出")
    parser.add_argument("--after-homing", action="store_true", help="目标跟踪就绪后自动连接本次部署驱动")
    try:
        args = parser.parse_args()
        run(args.check_mask, after_homing=args.after_homing)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        sys.exit(f"Student 部署：{exc}")
