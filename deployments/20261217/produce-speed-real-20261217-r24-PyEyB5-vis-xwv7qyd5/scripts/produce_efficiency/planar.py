"""Metric banana silhouette fallback for a supported FP 2D centre only."""

import numpy as np

from scripts.produce_wrist.bounds import clipped, inside
from sim.piper_fast_grasp.produce_camera import CameraView, supported_center
from sim.piper_fast_grasp.produce_layout import CENTER
from sim.piper_fast_grasp.produce_recovery import HALF

MODE = "FP 2D TABLE"


def banana_pose(cloud, plane, radius):
    """Fit the bent footprint in table XY. No extrapolation from prior frames."""
    if plane is None or len(cloud) < 1200 or not np.isfinite(cloud).all():
        return None
    xy = cloud[:, :2]
    h = cloud[:, 2] - (xy - CENTER) @ plane[:2] - plane[2]
    med, p95, p99 = np.percentile(h, [50, 95, 99])
    if not (0.011 < med < 0.026 and 0.016 < p95 < 0.033 and p99 < 0.039):
        return None
    axis = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
    basis = np.column_stack((axis, [-axis[1], axis[0]]))
    center = np.mean(xy, axis=0)
    uv = (xy - center) @ basis
    lo, hi = np.percentile(uv[:, 0], [1, 99])
    if not 0.129 < hi - lo < 0.192:
        return None
    mid = (lo + hi) / 2
    u = (uv[:, 0] - mid) / (hi - lo)
    bands = [uv[abs(u - i) < 0.095, 1] for i in (-0.38, -0.19, 0, 0.19, 0.38)]
    if min(map(len, bands)) < 0.07 * len(xy):
        return None
    widths = np.array([np.percentile(b, [5, 95]) for b in bands])
    if not np.all((0.014 < np.diff(widths)) & (np.diff(widths) < 0.052)):
        return None
    y = widths.mean(1)
    bend = (y[0] + y[-1]) / 2 - y[2]
    if not 0.004 < abs(bend) < 0.027 or abs(y[0] - y[-1]) > 0.017:
        return None
    # The banana mesh bends towards local +Y. Its grasp origin is close
    # to the middle of the body, 5 mm off the robust footprint midpoint.
    sign = np.sign(bend)
    xy = center + basis @ np.array([mid - sign * 0.005, np.mean(y[1:4])])
    yaw = np.arctan2(sign * axis[1], sign * axis[0])
    z = (xy - CENTER) @ plane[:2] + plane[2] + radius
    if not 0.010 < z < 0.025 or not inside(xy, yaw, CENTER, HALF):
        return None
    pose = np.eye(4)
    pose[:2, :2] = sign * basis
    pose[:3, 3] = [*xy, z]
    return pose


def usable(view, name, label):
    if "FP 3D" in label:
        return True
    pose = view.poses.get(name)
    return (
        name == "banana"
        and MODE in label
        and pose is not None
        and pose is getattr(view, "table_pose", None)
        and np.isfinite(pose).all()
    )


class TableView(CameraView):
    def track(self, rgb, depth, stamp):
        self.table_pose = None
        return super().track(rgb, depth, stamp)

    def locate(self, name, rgb, depth, mask, cloud, initial, tracked=None):
        result = super().locate(name, rgb, depth, mask, cloud, initial, tracked)
        if name != "banana" or result[0] != "FP 2D" or clipped(mask):
            return result
        m = self.models
        reason = self.rejections.get(name, "").split(" ", 1)[0]
        if reason not in ("HEIGHT", "Z", "ERROR", "FIT", "SHIFT"):
            return result
        pose = banana_pose(cloud, m.plane, m.support[name])
        if pose is None:
            return result
        projected = m.K @ np.linalg.solve(m.base, pose[:, 3])[:3]
        if projected[2] <= 0:
            return result
        uv = projected[:2] / projected[2]
        point = tuple(np.rint(uv).astype(int))
        if np.linalg.norm(uv - result[1]) > 23 or not supported_center(mask, *point):
            return result
        self.poses[name] = pose
        self.table_pose = pose
        return MODE, point
