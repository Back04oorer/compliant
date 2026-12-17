"""Device-free checks using the same projection and lock paths as 9 -> 4."""

from types import SimpleNamespace

import cv2
import numpy as np

from scripts.produce_retry.policy import inside
from scripts.produce_wrist.bounds import area
from sim.piper_fast_grasp.produce_camera import calibration
from sim.piper_fast_grasp.produce_recovery import CENTER, HALF, supported
from sim.piper_fast_grasp.produce_recovery_loop import FreshView
from sim.piper_fast_grasp.produce_recovery_real import Observation
from sim.piper_fast_grasp.produce_speed_real import supported as live_supported

from .runtime import Wrist21


def verify_zone(loop):
    if not isinstance(loop.actor.select, Wrist21):
        raise TypeError("r21 腕姿网络未加载")
    _, K, base, _ = calibration()
    polygon = area(K, base, CENTER, HALF)
    for x, y, allow in [
        (-0.41, -0.015, True),
        (-0.41, 0.16, True),
        (-0.475, 0.18, True),
        (-0.365, 0.18, True),
        (-0.51, 0.185, False),
        (-0.3345, 0.1546, False),
        (-0.41, -0.20, False),
        (-0.41, 0.195, False),
        (-0.56, -0.165, False),
        (-0.49, 0.165, False),
        (-0.35, 0.165, False),
    ]:
        xy = np.array([x, y])
        p = K @ np.linalg.solve(base, [x, y, 0.002, 1])[:3]
        projected = (
            cv2.pointPolygonTest(polygon, tuple((p[:2] / p[2]).tolist()), False) >= 0
        )
        pose = np.eye(4)
        pose[:3, 3] = [x, y, 0.0291]
        view = SimpleNamespace(
            poses={"lemon": pose},
            labels={"lemon": "FP 3D"},
            count={"lemon": 1},
            models=SimpleNamespace(support={"lemon": 0.0}),
        )
        fresh = FreshView()
        retry = Observation()
        for i in range(1, 5):
            stamp = retry.after + i * 0.02
            fresh.update(view, stamp, stamp)
            retry.update(view, stamp, stamp)
        lock = fresh.latest
        if not all(
            v == allow
            for v in (
                projected,
                supported(xy, 0),
                inside(xy, 0, CENTER, HALF),
                lock is not None,
                retry.candidate is not None,
            )
        ):
            raise RuntimeError(f"r21 轮廓、首抓、重抓范围不一致 {x} {y}")
        if lock and not live_supported(lock):
            raise RuntimeError("r21 执行范围不一致")
    print("r21 原区与 +Y 中段 · 投影、首抓及重锁边界检查通过", flush=True)
