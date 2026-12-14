"""Project the d435-right-cube Student's reset region into the fixed RGB camera."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CALIBRATION = ROOT / "data/legion_camera_calibration/Desktop/RoboSkillEVO/arm/config/top_d435_right/result.json"
SCENE = ROOT / "sim/piper_fast_grasp/d435_right_cube.xml"
TRAIN_CONFIG = ROOT / "outputs/lift20/d435_cube40_ik_01/config.json"
# Full XY sampling widths in gpu_env.py::reset, also used in env.py at start='home'.
HOME_SPAN = np.array([0.05, 0.09])
AMBER = (35, 195, 255)


class TrainingWorkspace:
    @classmethod
    def from_camera(cls, serial, intrinsics):
        calibration = json.loads(CALIBRATION.read_text())
        if serial != calibration["camera"]["serial"]:
            return None
        if calibration["robot_frame"] != "nero_base" or calibration["camera_frame"] != "realsense_color_optical_frame":
            raise ValueError("右臂标定的坐标系不匹配")
        config = json.loads(TRAIN_CONFIG.read_text())
        if config["scene"] != "d435-right-cube":
            raise ValueError("训练配置的场景不匹配")
        body = ET.parse(SCENE).find("./worldbody/body[@name='box']")
        center = np.array([float(value) for value in body.attrib["pos"].split()])
        # The calibrated D435i color stream has zero distortion at 640x480.
        if any(intrinsics.coeffs):
            raise ValueError("当前彩色相机内参含非零畸变，无法使用此针孔投影")
        return cls(np.asarray(calibration["T_base_camera"]), center,
                   HOME_SPAN * config["layout_scale"], intrinsics)

    def __init__(self, base_from_camera, center, span, intrinsics):
        self.base_from_camera = base_from_camera
        self.center = center
        self.half_span = span / 2
        xy = center[:2] + self.half_span * np.array([[-1,-1], [1,-1], [1,1], [-1,1], [0,0]])
        # Draw at the nominal cube-center height, using the live color stream's intrinsics.
        base_points = np.column_stack((xy, np.full(5, center[2]), np.ones(5)))
        camera = np.linalg.solve(base_from_camera, base_points.T).T[:, :3]
        if np.any(camera[:, 2] <= 0):
            raise ValueError("训练区域位于相机后方")
        pixels = camera[:, :2] / camera[:, 2, None]
        pixels = pixels * [intrinsics.fx, intrinsics.fy] + [intrinsics.ppx, intrinsics.ppy]
        self.pixels = np.rint(pixels).astype(np.int32)

    def draw(self, image, center_camera=None):
        polygon = self.pixels[:4]
        cv2.polylines(image, [polygon], True, (30, 30, 30), 4, cv2.LINE_AA)
        cv2.polylines(image, [polygon], True, AMBER, 2, cv2.LINE_AA)
        cv2.drawMarker(image, tuple(self.pixels[4]), AMBER, cv2.MARKER_CROSS, 11, 1, cv2.LINE_AA)
        x, y = polygon.min(axis=0)
        self.label(image, "Student grasp area", (max(3, min(int(x), image.shape[1]-153)), max(42, int(y)-7)))
        if center_camera is not None:
            xy = (self.base_from_camera @ np.r_[center_camera, 1])[:2]
            inside = np.all(np.abs(xy - self.center[:2]) <= self.half_span + 1e-9)
            caption = f"Cube center: {'IN' if inside else 'OUT'}   X {xy[0]*100:.1f}   Y {xy[1]*100:.1f} cm"
            self.label(image, caption, (10, image.shape[0]-12))

    @staticmethod
    def label(image, caption, anchor):
        cv2.putText(image, caption, anchor, cv2.FONT_HERSHEY_SIMPLEX, .52, (25,25,25), 3, cv2.LINE_AA)
        cv2.putText(image, caption, anchor, cv2.FONT_HERSHEY_SIMPLEX, .52, AMBER, 1, cv2.LINE_AA)
