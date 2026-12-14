"""Pen pivot calibration and registration of a stationary RGB camera, in mm."""

import cv2
import numpy as np

from .config import DEFAULT_BOARD
from .lenses import normalized_points, project_points
from .poses import board_pose

CORNERS = DEFAULT_BOARD.create().getChessboardCorners().astype(float)
MIN_PIVOTS = 6


def errors(delta):
    norms = np.linalg.norm(delta, axis=1)
    return {
        "rms_mm": float(np.sqrt(np.mean(norms**2))),
        "max_mm": float(max(norms)),
        "errors_mm": norms.tolist(),
        "delta_xyz_mm": delta.tolist(),
    }


def pivot(records):
    """R_i tip + t_i = fixed point. Solve for both unknown 3-vectors."""
    if len(records) < MIN_PIVOTS:
        raise ValueError("同一个固定点至少采集 6 个姿态。")
    poses = np.array([p["T_base_flange_mm"] for p in records])
    r, t = poses[:, :3, :3], poses[:, :3, 3]
    a = np.concatenate([r, -np.broadcast_to(np.eye(3), r.shape)], axis=2).reshape(-1, 6)
    sol, _, rank, singular = np.linalg.lstsq(a, -t.ravel(), rcond=None)
    if rank != 6 or singular[-1] / singular[0] < 0.045:
        raise ValueError("姿态分布不足。笔尖仍对准同一点，分别向前后、左右改变笔杆方向。")
    return dict(
        tip_flange_mm=sol[:3].tolist(),
        pivot_base_mm=sol[3:].tolist(),
        condition=float(singular[0] / singular[-1]),
        **errors(r @ sol[:3] + t - sol[3:]),
    )


def split(ids):
    """Interleave fit and validation on the actual visible board, in printed row order."""
    width = DEFAULT_BOARD.columns - 1
    groups = [[], []]
    for i in sorted(ids):
        row, col = divmod(i, width)
        groups[(row + col) % 2].append(int(i))
    for group in groups:
        xy = CORNERS[group, :2]
        if len(xy) < 6 or np.linalg.matrix_rank(xy - xy.mean(axis=0)) < 2:
            raise ValueError("请露出更多内角点，拟合和验证各需要至少 6 个分散的点。")
    return groups


def camera_points(ids, pixels, model):
    """Intersect the measured rays with the board plane estimated in this exposure."""
    obj = CORNERS[ids]
    xy = np.asarray(pixels, dtype=float)
    r, t = board_pose(obj, xy, model.K, model.D, lens_model=model.lens_model)
    normal = cv2.Rodrigues(r)[0][:, 2]
    if normal @ t.ravel() <= 0:
        raise ValueError("板面方向不正确，请检查标定板朝向。")
    image, _ = project_points(obj, r, t, model.K, model.D, lens_model=model.lens_model)
    rms = float(np.sqrt(np.mean(np.sum((image.reshape(-1, 2) - xy) ** 2, axis=1))))
    rays = normalized_points(xy, model.K, model.D, lens_model=model.lens_model)
    rays = np.column_stack([rays.reshape(-1, 2), np.ones(len(ids))])
    if not np.isfinite(rms) or rms > 1.5 or min(rays @ normal) < 0.1:
        raise ValueError("板面重投影误差过大或视角过斜，请检查反光、平整度及板型。")
    xyz = rays * ((normal @ t.ravel()) / (rays @ normal))[:, None]
    return {"ids": ids, "camera_mm": xyz.tolist(), "rms_px": rms}


def tip_position(record, tip):
    return (np.array(record["T_base_flange_mm"]) @ np.r_[tip, 1])[:3]


def register(camera, base):
    """Rigid registration, no scale fit. Non-collinear planar points have rank two."""
    src, dst = np.asarray(camera), np.asarray(base)
    a, b = src.mean(axis=0), dst.mean(axis=0)
    u, singular, vt = np.linalg.svd((src - a).T @ (dst - b))
    if singular[1] < 1e-6 or singular[1] < 0.02 * singular[0]:
        raise ValueError("触点过于集中或共线，无法求解。")
    transform = np.eye(4)
    rot = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    transform[:3, :3] = rot
    transform[:3, 3] = b - rot @ a
    return transform


def score(group, touches, transform):
    src = np.array(group["camera_mm"])
    if [p["id"] for p in touches] != group["ids"]:
        raise ValueError("触点和相机角点不对应。")
    predicted = src @ transform[:3, :3].T + transform[:3, 3]
    return dict(ids=group["ids"], **errors(predicted - [p["tip_base_mm"] for p in touches]))


def check_stationary(ref, current):
    first = dict(zip(ref["ids"], ref["pixels"]))
    last = dict(zip(current["ids"], current["pixels"]))
    common = sorted(first.keys() & last.keys())
    if len(common) < 8:
        raise ValueError("两次拍照的共同角点不足，请移开遮挡后重试。")
    shift = np.linalg.norm([np.subtract(first[i], last[i]) for i in common], axis=1)
    return {
        "shared": len(common),
        "median_px": float(np.median(shift)),
        "p90_px": float(np.percentile(shift, 90)),
        "moved": bool(np.median(shift) > 1.25 or np.percentile(shift, 90) > 2.5),
    }
