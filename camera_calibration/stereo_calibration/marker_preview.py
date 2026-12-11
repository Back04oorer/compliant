"""Legacy marker-preview helpers. Numerical fitting uses ChArUco corners instead."""

import cv2
import numpy as np
from cv2 import aruco

from .config import DEFAULT_BOARD


def create_charuco_board(config=DEFAULT_BOARD):
    return config.geometry()


def setup_detector(config=DEFAULT_BOARD):
    """Configure the marker detector used by capture and stereo modules."""
    parameters = aruco.DetectorParameters()
    parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    aruco_dict = config.create().getDictionary()
    detector = aruco.ArucoDetector(aruco_dict, parameters)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_strong = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(6, 6))
    return detector, clahe, clahe_strong


def detect_markers_robust(gray, detector, clahe, clahe_strong, marker_3d, board):
    """Detect markers while preserving the legacy helper return contract."""
    # Native marker localization and board-assisted recovery on original pixels.
    corners, ids, rejected = detector.detectMarkers(gray)
    count = 0 if ids is None else len(ids)
    if count == 0 or ids is None:
        return None, None, None, None

    refined = detector.refineDetectedMarkers(gray, board, corners, ids, rejected)
    corners_refined, ids_refined = refined[0], refined[1]
    if ids_refined is None:
        return None, None, None, None

    object_points = []
    image_points = []
    kept_corners = []
    kept_ids = []
    height, width = gray.shape[:2]
    # OpenCV bindings may return IDs as either (N,) or (N, 1).
    flat_ids = np.asarray(ids_refined, dtype=np.int32).reshape(-1)
    for marker_corners, marker_id_value in zip(corners_refined, flat_ids):
        marker_id = int(marker_id_value)
        points = np.asarray(marker_corners, dtype=np.float32).reshape(4, 2)
        inside = (
            np.all(np.isfinite(points))
            and np.all(points[:, 0] >= 0)
            and np.all(points[:, 0] < width)
            and np.all(points[:, 1] >= 0)
            and np.all(points[:, 1] < height)
        )
        if marker_id not in marker_3d or not inside:
            continue
        object_points.append(marker_3d[marker_id])
        image_points.append(points)
        kept_corners.append(points.reshape(1, 4, 2))
        kept_ids.append([marker_id])

    if len(object_points) < 6:
        return None, None, None, None

    return (
        np.asarray(object_points, dtype=np.float32).reshape(-1, 1, 3),
        np.asarray(image_points, dtype=np.float32).reshape(-1, 1, 2),
        kept_corners,
        np.asarray(kept_ids, dtype=np.int32),
    )
