"""Board pose estimation in a camera's forward coordinate frame."""

import cv2
import numpy as np

from .lenses import normalized_points
from .opencv import points


def board_pose(objects, images, K, D, *, lens_model="fisheye"):
    # Retain the inverse-convergence guard for both lens families.
    bearings = normalized_points(images, K, D, lens_model=lens_model)
    if lens_model == "fisheye":
        # Native fisheye PnP solves in undistorted pixel coordinates. Iterative
        # PnP with identity intrinsics can stop early at normalized ray scale,
        # particularly for distant planar targets.
        ok, rvec, tvec = cv2.fisheye.solvePnP(points(objects, 3), points(images, 2), K, D)
    else:
        ok, rvec, tvec = cv2.solvePnP(points(objects, 3), bearings, np.eye(3), np.zeros(4))
    if not ok or not np.isfinite(tvec).all() or not np.isfinite(rvec).all():
        raise ValueError("Board pose could not be estimated.")
    camera_points = np.asarray(objects).reshape(-1, 3) @ cv2.Rodrigues(rvec)[0].T + tvec.reshape(3)
    if np.any(camera_points[:, 2] <= 0):
        raise ValueError("Board pose could not be estimated in front of the camera.")
    return rvec, tvec
