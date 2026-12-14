"""Measured NERO base_link -> flange_link for a hand-held pen. No driver or control API."""

import hashlib
import json
import os
import subprocess
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from . import pen_feedback

URDF = Path(__file__).resolve().parents[2] / "sim/assets/agx_arm_description/nero_with_gripper.urdf"


def read_window():
    # Keep ROS libraries and the SDK / OpenCV environment in different interpreters.
    cmd = [
        "/bin/bash",
        "-c",
        'source /opt/ros/jazzy/setup.bash && exec /usr/bin/python3 -sP -B "$1"',
        "topcam-feedback",
        str(Path(pen_feedback.__file__).resolve()),
    ]
    env = os.environ.copy()
    for key in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH"):
        env.pop(key, None)
    try:
        result = subprocess.run(
            cmd, check=False, capture_output=True, text=True, timeout=6, env=env
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("等待右从臂超时，请检查 ROS。") from exc
    if result.returncode:
        raise ValueError(result.stderr.strip()[-320:] or "无法读取右从臂。")
    return json.loads(result.stdout)


class Flange:
    def __init__(self, path=URDF):
        content = path.read_bytes()
        self.sha256 = hashlib.sha256(content).hexdigest()
        root = ElementTree.fromstring(content)
        self.origins, self.axes = [], []
        parent = "base_link"
        for name in [*pen_feedback.NAMES[:-1], "flange_joint"]:
            j = root.find(f"joint[@name='{name}']")
            fixed = name == "flange_joint"
            if (
                j is None
                or j.find("parent").get("link") != parent
                or j.get("type") != ("fixed" if fixed else "revolute")
            ):
                raise ValueError("URDF 与 NERO 右臂的七轴法兰链不匹配。")
            parent = j.find("child").get("link")
            origin = j.find("origin")
            mat = np.eye(4)
            mat[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy"), sep=" ")
            ).as_matrix()
            mat[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ") * 1000
            self.origins.append(mat)
            if not fixed:
                self.axes.append(np.fromstring(j.find("axis").get("xyz"), sep=" "))
        if parent != "flange_link":
            raise ValueError("URDF 缺少 flange_link。")

    def poses(self, q):
        """Batched URDF FK. Joint angles in radians, all translations in mm."""
        out = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
        for i, axis in enumerate(self.axes):
            out = out @ self.origins[i]
            out[:, :3, :3] = (
                out[:, :3, :3] @ Rotation.from_rotvec(q[:, i : i + 1] * axis).as_matrix()
            )
        return out @ self.origins[-1]

    def measure(self, readings, tip=None):
        samples = np.asarray(readings, dtype=float)
        if (
            samples.ndim != 2
            or samples.shape[1] != 9
            or len(samples) < 10
            or not np.isfinite(samples).all()
            or samples[-1, 0] - samples[0, 0] < 0.4
            or np.any(np.diff(samples[:, 0]) <= 0)
            or np.any(np.diff(samples[:, 0]) > 0.1)
        ):
            raise ValueError("右臂反馈无效或不连续。")
        q = samples[:, 1:8]
        poses = self.poses(q)
        points = poses[:, :3, 3].copy()
        if tip is not None:
            points += poses[:, :3, :3] @ np.asarray(tip)
        span = float(np.linalg.norm(np.ptp(points, axis=0)))
        if span > 1.0 or np.max(np.ptp(q, axis=0)) > 0.006 or np.ptp(samples[:, 8]) > 0.001:
            raise ValueError("检测到移动。轻触后保持手臂和笔尖稳定，直到采集结束。")
        mean = q.mean(axis=0)
        return {
            "T_base_flange_mm": self.poses(mean[None, :])[0].tolist(),
            "q_rad": mean.tolist(),
            "gripper_mm": float(samples[:, 8].mean() * 1000),
            "first_stamp": float(samples[0, 0]),
            "last_stamp": float(samples[-1, 0]),
            "count": len(q),
            "motion_mm": span,
        }
