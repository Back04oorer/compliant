"""Rendered RGB-D observations and uncut real-speed recording for the relay."""

import subprocess

import cv2
import mujoco
import numpy as np

from .foundation_pose import camera_intrinsics
from .produce_arc_video import DARK, MINT, WHITE, H, W, label, project
from .produce_vision import Models


def connect(t, stack):
    camera = t.m.camera("grasp_top").id
    K = camera_intrinsics(t.m, camera, 640, 480)
    base = np.eye(4)
    base[:3, :3] = t.d.cam_xmat[camera].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    base[:3, 3] = t.d.cam_xpos[camera]
    t.vision.models = Models(K, base)
    renderer = stack.enter_context(mujoco.Renderer(t.m, 480, 640))

    def observe():
        renderer.update_scene(t.d, camera=camera)
        rgb = renderer.render()
        renderer.enable_depth_rendering()
        try:
            depth = renderer.render()
        finally:
            renderer.disable_depth_rendering()
        t.vision.update(rgb, depth, t.clock * 0.01)

    t.observe = observe


def recording(table, stack, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ".venv-lift/bin/ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        "50",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]

    def finish(proc):
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Failed to encode recording")

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    stack.callback(finish, proc)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [-0.36, -0.21, 0.25]
    cam.distance, cam.azimuth, cam.elevation = 1.26, 3, -14
    renderer = stack.enter_context(mujoco.Renderer(table.m, H, W))
    trail = []
    source = "FoundationPose" if table.vision.models else "Sim pose"

    def frame(t):
        last = t.last_release
        if last and last.released == t.clock:
            trail.clear()
        if last and not last.impact:
            trail.append(t.d.body(last.name).xipos.copy())
        if t.clock % 2:
            return True
        renderer.update_scene(t.d, camera=cam)
        im = renderer.render()
        if trail and t.clock - last.released < 100:
            pts = project(renderer.scene, trail)
            for pt in pts[::2]:
                cv2.circle(im, pt, 3, DARK, -1, cv2.LINE_AA)
                cv2.circle(im, pt, 2, MINT, -1, cv2.LINE_AA)
            cv2.circle(im, pts[0], 5, WHITE, 1, cv2.LINE_AA)
        cv2.rectangle(im, (0, 0), (W, 44), DARK, -1)
        label(im, (20, 29), "NERO    /    CONTINUOUS PPO", MINT, 0.6)
        label(im, (400, 29), f"MuJoCo   +   {source}", WHITE, 0.55)
        label(im, (762, 29), f"1x     {t.clock * 0.01:05.2f} s", WHITE, 0.58)
        cv2.rectangle(im, (0, H - 51), (W, H), DARK, -1)
        label(
            im, (20, H - 19), t.active.uid.upper() if t.active else "PAD", WHITE, 0.58
        )
        phase = (
            "NEXT  " + t.active.following.upper()
            if t.active and t.active.following
            else t.phase.upper()
        )
        label(im, (202, H - 19), phase, MINT, 0.55)
        if last:
            label(
                im,
                (466, H - 19),
                f"{last.uid.upper()}    +{last.rise_m * 100:.1f} cm",
                MINT,
                0.58,
            )
        label(im, (803, H - 19), f"Tray  {t.passed}/{t.completed}", WHITE, 0.58)
        proc.stdin.write(im.tobytes())
        return True

    return frame
