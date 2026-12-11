"""Known-geometry camera observations, independent of the fitting implementation."""

import cv2
import numpy as np

from stereo_calibration.config import BoardConfig
from stereo_calibration.observations import Observation


def observations(count=20, seed=42, *, lens_model="fisheye", board=None):
    board = board or BoardConfig()
    objects = board.create().getChessboardCorners().astype(np.float64).reshape(1, -1, 3)
    K = np.array([[410.0, 0.0, 640.0], [0.0, 405.0, 360.0], [0.0, 0.0, 1.0]])
    D = np.array([-0.03, 0.002, -0.0001, 0.00001])
    if lens_model != "fisheye":
        K[0, 0], K[1, 1] = 700., 695.
        D = np.array([-0.08, 0.01, 0.0004, -0.0002, -0.001])
        if lens_model == "rational":
            D = np.r_[D, [0.001, -0.0002, 0.00001]]
    project = cv2.fisheye.projectPoints if lens_model == "fisheye" else cv2.projectPoints
    R = cv2.Rodrigues(np.array([0.003, -0.008, 0.001]))[0]
    T = np.array([-60.0, 0.5, 0.3])
    rng = np.random.default_rng(seed)
    result = []
    for i in range(count):
        r = rng.uniform([-0.6, -0.6, -0.3], [0.6, 0.6, 0.3])
        t = rng.uniform([-190, -100, 350], [0, 20, 700])
        rr = cv2.Rodrigues(R @ cv2.Rodrigues(r)[0])[0]
        right_t = R @ t + T
        left = project(objects, r, t, K, D)[0].reshape(-1, 2)
        right = project(objects, rr, right_t, K, D)[0].reshape(-1, 2)
        ids = np.arange(objects.shape[1], dtype=np.int32)
        result.append(Observation(f"synthetic-{i}", (1280, 720), ids, left, ids.copy(), right))
    return board, result, K, D, R, T


def regional_observations(board, K, D, R, T):
    """Known poses covering each guide region, independent of the fitted model."""
    from stereo_calibration.guidance import POSITIONS

    obj = board.create().getChessboardCorners().astype(np.float64).reshape(1, -1, 3)
    centre = np.array([board.columns * board.square_mm / 2, board.rows * board.square_mm / 2, 0.0])
    result = []
    for i, (name, x, y) in enumerate(POSITIONS):
        ray = cv2.fisheye.undistortPoints(np.array([[[x * 1280, y * 720]]]), K, D).reshape(2)
        r = np.array([0.1 * (i % 3 - 1), 0.12 * (i % 2 * 2 - 1), 0.02])
        t = np.r_[ray * 500, 500.0] - cv2.Rodrigues(r)[0] @ centre
        left = cv2.fisheye.projectPoints(obj, r, t, K, D)[0].reshape(-1, 2)
        rr = cv2.Rodrigues(R @ cv2.Rodrigues(r)[0])[0]
        right = cv2.fisheye.projectPoints(obj, rr, R @ t + T, K, D)[0].reshape(-1, 2)
        ids = np.arange(len(left), dtype=np.int32)
        result.append(Observation(name, (1280, 720), ids, left, ids.copy(), right))
    return result


def view_at(board, K, D, R, T, target, *, depth=420.0, rotation=(0.0, 0.0, 0.0), name="view"):
    """A known stereo view whose board centre projects to ``target``; out-of-image corners absent."""
    obj = board.create().getChessboardCorners().astype(np.float64)
    centre = np.array([board.columns * board.square_mm / 2, board.rows * board.square_mm / 2, 0])
    ray = cv2.fisheye.undistortPoints(
        np.array([[[target[0] * 1280, target[1] * 720]]]), K, D).reshape(2)
    r = np.asarray(rotation, dtype=float)
    t = np.r_[ray * depth, depth] - cv2.Rodrigues(r)[0] @ centre
    left = cv2.fisheye.projectPoints(obj.reshape(1, -1, 3), r, t, K, D)[0].reshape(-1, 2)
    rr = cv2.Rodrigues(R @ cv2.Rodrigues(r)[0])[0]
    right = cv2.fisheye.projectPoints(obj.reshape(1, -1, 3), rr, R @ t + T, K, D)[0].reshape(-1, 2)
    eyes = []
    for pixels in (left, right):
        keep = np.all((pixels >= 1) & (pixels < [1279, 719]), axis=1)
        eyes += [np.flatnonzero(keep).astype(np.int32), pixels[keep]]
    return Observation(name, (1280, 720), *eyes)


def corner_views(board, K, D, R, T, name, count):
    """Distinct far-corner training views (varied tilt and distance) for one image corner."""
    from stereo_calibration.guidance import CORNER_TARGETS

    tilts = [(0, 0, 0), (0.35, 0, 0), (0, 0.35, 0), (-0.3, 0, 0.2), (0, -0.3, 0), (0.25, 0.25, 0.4),
             (-0.2, 0.2, -0.3), (0.2, -0.2, 0.6), (0.4, 0.1, -0.5)]
    return [view_at(board, K, D, R, T, CORNER_TARGETS[name], depth=380 + 25 * i,
                    rotation=tilts[i % len(tilts)], name=f"{name}-{i}") for i in range(count)]
