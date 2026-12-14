"""右从臂只读预览。仅监听反馈，每次从实测姿态重新计算一步。"""
import argparse
from contextlib import ExitStack
import json
import os
import sys
import tempfile
import time

# Use the same actor, gripper mapping, vision worker and one-step MuJoCo IK as deployment.
from .student_right import Controller, Vision
from .student_trial import PERIOD, MAX_POSE_AGE
from can_by_serial import resolve_can
from student_feedback import LiveFeedback
from workspace_overlay import CALIBRATION, TrainingWorkspace
import cv2
import mujoco
import numpy as np
import pyrealsense2 as rs

WINDOW = "Brian | Student | READ ONLY"
AMBER = (55, 193, 255)
CYAN = (240, 218, 80)


def predict(ctrl, state, frame):
    if not frame.registration or frame.pose is None or frame.error:
        return None
    def fresh():
        now = time.monotonic()
        return 0 <= now-frame.stamp <= MAX_POSE_AGE and 0 <= now-state.stamp <= .15
    if not fresh():
        return None
    result = ctrl.predict(state, frame.pose)
    return result if fresh() else None


def label(img, y, text, color=(235, 240, 240)):
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .49, color, 1, cv2.LINE_AA)


def panel(frame, state, area, K, result, sim, status, offset, hz, scale):
    image = frame.image.copy()
    area.draw(image, frame.transform[:3, 3] if result else None)
    side = np.full_like(image, (32, 29, 24))
    label(side, 25, "READ ONLY   /   NO COMMANDS     |     Auto cube tracking     Q exit", CYAN)
    label(side, 50, status, AMBER)
    if state is not None:
        label(side, 76, "J1-7 deg   " + "  ".join(f"{v:.1f}" for v in np.degrees(state.q)))
        label(side, 99, f"Grip {state.width*1000:.1f} mm    Effort {state.effort:+.2f} N    Start error {offset:.1f} deg")
    if result:
        action, target, tips = result
        from Utils import draw_posed_3d_box
        image = draw_posed_3d_box(K, img=image, ob_in_cam=frame.transform, bbox=frame.bounds)
        pixels = K @ np.linalg.solve(area.base_from_camera, np.c_[tips, np.ones(2)].T)[:3]
        if np.all(pixels[2] > 0):
            a, b = np.rint((pixels[:2]/pixels[2]).T).astype(int)
            cv2.arrowedLine(image, tuple(a), tuple(b), CYAN, 2, tipLength=.45)
        xyz = " ".join(f"{v:+.2f}" for v in action[:3]*(8*scale))
        label(side, 123, f"Policy XYZ mm  {xyz}    yaw {np.degrees(action[3]*(.035*scale)):+.2f} deg    grip {50*(action[4]+1):.1f} mm")
        label(side, 147, "IK delta deg   " + "  ".join(f"{v:+.2f}" for v in np.degrees(target[:7]-state.q)))
        label(side, 172, f"MuJoCo   /   one step from feedback      {hz:.1f} predictions/s", CYAN)
        if sim is not None:
            side[180:, :] = sim
    return np.hstack((image, side))


def run(check_inputs=False):
    binding = os.environ.get("NERO_RIGHT_FOLLOWER_CAN", "")
    if not binding.startswith("serial:"):
        raise ValueError("缺少右从臂 USB 序列号绑定")
    interface = resolve_can(binding[7:])
    serial = json.loads(CALIBRATION.read_text())["camera"]["serial"]
    if not check_inputs and not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        raise ValueError("请在 Legion 图形桌面运行，终端检查可用 --check-inputs")
    print(f"只读推理 | {interface} {binding} | D435i {serial} | 无运动指令", flush=True)
    print("自动跟踪黄框内的黑块，Q/Esc 退出。起姿偏差大时，输出仅供诊断。", flush=True)
    ctrl = Controller()
    pipeline, config = rs.pipeline(), rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    with ExitStack() as stack:
        stack.callback(ctrl.env.close)
        renderer = stack.enter_context(mujoco.Renderer(ctrl.env.model, height=300, width=640))
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [-.12, -.14, .22]
        camera.distance, camera.azimuth, camera.elevation = 1.15, 42, -28
        profile = pipeline.start(config)
        stack.callback(pipeline.stop)
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().intrinsics
        area = TrainingWorkspace.from_camera(serial, intr)
        if area is None:
            raise ValueError("右臂标定与顶视相机不匹配")
        K = np.float32([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="student-observe-"))
        vision = stack.enter_context(Vision(pipeline, scale, K, area, tmp, inputs_only=check_inputs))
        feedback = stack.enter_context(LiveFeedback(interface))
        if not check_inputs:
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
            stack.callback(cv2.destroyAllWindows)
        count = 0
        hz = rendered_at = 0.
        sim = None
        start = measured_at = deadline = time.monotonic()
        last_error = ""
        while True:
            time.sleep(max(0., deadline-time.monotonic()))
            now = time.monotonic()
            deadline = max(deadline+PERIOD, now)
            if vision.error:
                raise RuntimeError(f"RGB-D 采集或跟踪中断：{vision.error}")
            if not check_inputs:
                key = cv2.waitKey(1) & 255
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return
            frame = vision.frame
            if check_inputs and now-start > 6:
                raise RuntimeError("未收到新鲜完整的 RGB-D 和 CAN 反馈")
            if frame is None:
                continue
            try:
                state = feedback.read()
            except ValueError:
                state = None
            offset = np.degrees(max(abs(np.asarray(state.q)-ctrl.env.start_joints))) if state else 0.
            if check_inputs:
                if state and frame.number >= 15 and 0 <= time.monotonic()-frame.stamp <= MAX_POSE_AGE and np.any(frame.depth > 0):
                    renderer.update_scene(ctrl.env.reference, camera=camera)
                    renderer.render()
                    print(f"实时输入正常，帧 {frame.number}，七轴起姿最大偏差 {offset:.1f}°，夹爪 {state.width*1000:.1f} mm。输入检查完成。")
                    return
                continue
            result = predict(ctrl, state, frame) if state else None
            if result is not None:
                count += 1
                outside = np.any(abs(frame.pose[:2]-area.center[:2]) > area.half_span)
                status = "Tracking cube"
                if offset > np.degrees(.18) or outside or state.width < .06 or abs(frame.pose[2]-area.center[2]) > .018:
                    status = "Outside training start range   /   diagnostic only"
                if sim is None or now-rendered_at >= .1:
                    renderer.update_scene(ctrl.env.reference, camera=camera)
                    sim = renderer.render()[:, :, ::-1].copy()
                    rendered_at = now
            else:
                sim = None
                status = "Auto: looking for black cube"
                if frame.error:
                    status = "Tracking lost   /   searching"
                elif state is None:
                    status = "Waiting for fresh CAN feedback"
                elif frame.pose is not None:
                    status = "Stale input   /   predictions suspended"
            if frame.error and frame.error != last_error:
                print(frame.error, flush=True)
            last_error = frame.error
            if now-measured_at >= 1:
                hz, count, measured_at = count/(now-measured_at), 0, now
            cv2.imshow(WINDOW, panel(frame, state, area, K, result, sim, status, offset, hz, getattr(ctrl.env, "cartesian_scale", 1.)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--check-inputs", action="store_true", help="无窗口检查实时 RGB-D 和 CAN 输入后退出")
    try:
        run(parser.parse_args().check_inputs)
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        sys.exit(f"只读推理退出：{exc}")
