"""Pinned TopCam student and PPO references. No CAN, ROS or camera access here."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import cv2
import numpy as np

from . import mit_student
from .foundation_pose import camera_intrinsics

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "data/calibration/reports/2026-12-14/topcam_right_2026-12-14.json"
GRIPPER = ROOT / "config/student_right_gripper.json"
SERIAL = "947522072236"
SIZE = (640, 480)
CANDIDATES = {
    "centered": ("timing_10/curve5", "140e5b68577ea86e2369fdd6212487b484f934360eede1b8698e7e7c98c23962"),
    "wide": ("topcam_30cm_01/fit_final", "288ea6424e604d36217b072f78dc87c5bf12ef19609fdcbba7b892a68519859f"),
    "student": ("topcam_fp_06_distill_01/fit", mit_student.TOPCAM_STUDENT_SHA256),
    "04": ("mit_ppo_topcam_20261214_100hz_mj410_04", "1ddf0cccfa9c138673f637bd621a5398b1bd72f485e01a793aca89ccd544df62"),
    "06": ("mit_ppo_topcam_20261214_100hz_mj410_06/paired", "48af9efe5c11bea53e05f8bc49d7180fcf611221facc0f8fe06ab3ed8c789020"),
}


def require_digest(path, expected):
    if mit_student.digest(path) != expected:
        raise ValueError(f"TopCam 文件与训练版本不符 {path}")


def load(policy, mesh):
    folder, digest = CANDIDATES[policy]
    checkpoint = ROOT / "outputs/pose_student" / folder / ("ppo_000.pt" if policy=="centered" else "student.pt")
    require_digest(checkpoint, digest)
    require_digest(REPORT, "7b4ae94f7cabad528e42abb0b9e15d6e55a675d14e7079bb5895dbe1ff21a9ca")
    require_digest(GRIPPER, "d05791e973fd6bf27ffe502670bd15bfb400c58007e0788b98ca1b1c46f8b213")
    require_digest(mesh, "7a1abc138933709b77f24e59268e09b6a1de448f64a658de9f6ccacace9f8f52")
    actor = mit_student.load(checkpoint)
    if (actor.wide != (policy in ("wide", "centered")) or actor.centered != (policy == "centered")
            or actor.lift_feedback != (mit_student.TOPCAM_LIFT if policy == "centered" else None)):
        raise ValueError("TopCam 权重与所选工作区不符")
    if (actor.scene_name, actor.control_hz) != (mit_student.TOPCAM_SCENE, 100):
        raise ValueError("TopCam 需要 2026-12-14 重建场景、重力补偿和 100 Hz 权重")
    ctrl = mit_student.MitStudent(actor)
    camera = TopCam(json.loads(REPORT.read_text()), ctrl.env)
    return checkpoint, ctrl, camera


class TopCam:
    def __init__(self, report, env):
        from workspace_overlay import TrainingWorkspace
        if (report["camera"]["serial"] != SERIAL or report["camera"]["image_size"] != list(SIZE)
                or report["camera"]["fps"] != 30 or report["robot_frame"] != "base_link"
                or report["camera_frame"] != "realsense_color_optical_frame" or report["translation_unit"] != "m"):
            raise ValueError("TopCam 相机或右臂标定坐标系不符")
        K = np.array(report["intrinsics"]["K"], dtype=float)
        distortion = np.array(report["intrinsics"]["D"], dtype=float)
        transform = np.array(report["T_base_camera"], dtype=float)
        # MuJoCo's camera looks down -Z. The tracker already returns optical coordinates.
        env.reset(seed=0)
        cam = env.model.camera("grasp_top").id
        optical = env.data.cam_xmat[cam].reshape(3, 3) @ np.diag([1., -1., -1.])
        if (not np.allclose(camera_intrinsics(env.model, cam, *SIZE), K, atol=5e-5, rtol=0)
                or not np.allclose(optical, transform[:3, :3], atol=1e-7, rtol=0)
                or not np.allclose(env.data.cam_xpos[cam], transform[:3, 3], atol=1e-7, rtol=0)):
            raise ValueError("TopCam 标定与 MuJoCo 相机不一致")
        self.K = K.astype(np.float32)
        self.maps = cv2.initUndistortRectifyMap(K, distortion, None, K, SIZE, cv2.CV_32FC1)
        intr = SimpleNamespace(fx=K[0, 0], fy=K[1, 1], ppx=K[0, 2], ppy=K[1, 2])
        self.area = TrainingWorkspace(transform, np.r_[env.layout_center, env.surface+.020],
                                      2*env.layout_half_span, intr)

    def rectify(self, image, depth):
        # Both arrays are in the original color grid after rs.align. Never blend depths.
        if image.shape != (480, 640, 3) or depth.shape != (480, 640):
            raise ValueError("TopCam 需要 640 × 480 对齐 RGB-D")
        return (cv2.remap(image, *self.maps, cv2.INTER_LINEAR),
                cv2.remap(depth, *self.maps, cv2.INTER_NEAREST))


def offline_check(ctrl, camera):
    if ctrl.actor.centered:
        print("20 × 30 cm 相机居中版 · 抬升反馈，近基座边缘可能出画。", flush=True)
    elif ctrl.actor.wide:
        print("30 × 30 cm 实验版，边缘抬升时方块可能离开视野。", flush=True)
    if ctrl.fast_close:
        from .student_trial import TOPCAM_CLOSE_LEAD
        print(f"TopCam Student 闭爪提前量最大 {TOPCAM_CLOSE_LEAD*1000:.0f} mm，"
              "40 mm 起恢复原范围，张爪与回位不变。", flush=True)
    state = SimpleNamespace(q=ctrl.env.start_joints, width=.076, qd=np.zeros(7))
    pose = np.r_[camera.area.center, 1., 0., 0., 0.]
    _, target, tips = ctrl.predict(state, pose)
    ctrl.check(state, pose, target, tips, camera.area, None)
    print(f"TopCam {SERIAL}  MIT {ctrl.control_hz} Hz  起姿 {np.round(state.q, 6)} rad  76 mm\n"
          f"方块中心 {camera.area.center} m  黄框中心 {camera.area.pixels[-1]} px  离线首步通过", flush=True)


class Window:
    """HighGUI stays on the main thread. It never queues a backlog of images or starts."""
    def __init__(self):
        self.image = None
        self.keys = deque(maxlen=1)
        self.closed = threading.Event()
        self.can_return = False

    def key(self):
        if self.closed.is_set():
            return ord("q")
        return self.keys.popleft() if self.keys else -1

    def run(self, title, worker):
        cv2.namedWindow(title)
        try:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="topcam-policy") as executor:
                future = executor.submit(worker)
                shown = None
                try:
                    while not future.done():
                        image = self.image
                        if image is not None and image is not shown:
                            cv2.imshow(title, image)
                            shown = image
                        key = cv2.waitKey(5) & 255
                        if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                            break
                        keys = b"nNgGrR" if self.can_return else b"nNgG"
                        if key in b"sS" or (key in keys and not self.keys):
                            self.keys.append(key)
                finally:
                    self.closed.set()
                future.result()
        finally:
            cv2.destroyAllWindows()
