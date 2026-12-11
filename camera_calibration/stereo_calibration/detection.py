"""Multiscale ChArUco detection with OpenCV refinement in original sensor pixels."""

from dataclasses import dataclass

import cv2
import numpy as np
from cv2 import aruco

DEFAULT_MIN_CHARUCO_CORNERS = 12
# Corner localization reliability. Blur (motion, focus, soft fisheye periphery) makes a
# chessboard saddle ill-defined, so its subpixel position then depends on the refinement
# window. The spread across these windows is a contrast-independent blur measure in pixels.
SPREAD_WINDOWS = (3, 4, 5, 6)
# A capture is refused when the median corner in either eye is this uncertain. On the
# 3 November session the median image scored 0.16 px; 1 of 286 eye-images exceeded 1.0 px.
CORNER_SPREAD_LIMIT_PX = 1.0
_SPREAD_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)


def corner_spread(gray, corners):
    """Per-corner diameter (px) of subpixel positions refined with different windows.

    Diagnostic only: detected corner positions are never replaced by these results.
    """
    corners = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    if not len(corners):
        return np.empty(0)
    image = np.asarray(gray, dtype=np.float32)
    results = []
    for window in SPREAD_WINDOWS:
        refined = corners.reshape(-1, 1, 2).copy()
        cv2.cornerSubPix(image, refined, (window, window), (-1, -1), _SPREAD_CRITERIA)
        results.append(refined.reshape(-1, 2))
    results = np.stack(results)
    return 2 * np.linalg.norm(results - results.mean(axis=0), axis=2).max(axis=0)


def blurred_eyes(quality, limit=CORNER_SPREAD_LIMIT_PX):
    """Eyes whose median corner is too uncertain to capture, as (eye, median px) pairs."""
    blurred = []
    for eye, item in zip(("left", "right"), quality):
        value = (item or {}).get("corner_spread_median_px")
        if value is not None and value > limit:
            blurred.append((eye, float(value)))
    return blurred


@dataclass
class CharucoDetection:
    """Reliable ChArUco corners detected in one grayscale image."""

    corners: np.ndarray
    ids: np.ndarray
    marker_count: int
    scale: float
    variant: str


def setup_charuco_detector(board):
    """Create the detector used for multiscale intrinsic observations."""
    parameters = aruco.DetectorParameters()
    # Extend OpenCV's documented adaptive-threshold search for large markers.
    # Native 23px defaults miss IDs in these recordings; this changes marker
    # discovery only, not ChArUco's interpolation or refinement parameters.
    parameters.adaptiveThreshWinSizeMax = 53
    # OpenCV recommends leaving marker corners unrefined when interpolating
    # ChArUco with local homographies: nearby chess squares can pull their
    # subpixel windows away from the marker boundary. ChArUco chess corners
    # are localized by CharucoDetector itself in the original image.
    # https://docs.opencv.org/4.13.0/df/d4a/tutorial_charuco_detection.html
    parameters.cornerRefinementMethod = aruco.CORNER_REFINE_NONE
    charuco = aruco.CharucoParameters()
    # Reconsider rejected marker candidates using the known board arrangement.
    # This recovers weakly decoded markers before interpolating their corners;
    # no temporal history or fitted camera model is used to invent detections.
    charuco.tryRefineMarkers = True
    return aruco.CharucoDetector(board, charuco, parameters)


def detect_charuco_robust(
    gray,
    board,
    detector=None,
    min_corners=DEFAULT_MIN_CHARUCO_CORNERS,
    scales=(1.0, 1.5, 2.0),
    *,
    fast_path=True,
):
    """Return the strongest valid ChArUco detection across scale and contrast."""
    detector = detector or setup_charuco_detector(board)
    candidates = []
    total = len(board.getChessboardCorners())

    def native_result(corners, ids, marker_corners, marker_ids, scale, variant):
        # Scale/contrast variants recover marker identities only. Ask the native
        # ChArUco implementation to localize their junctions in original pixels.
        # It owns interpolation, adaptive windows and subpixel refinement.
        if scale != 1.0 or variant != "raw":
            original_markers = [
                np.asarray((c + 0.5) / scale - 0.5, dtype=np.float32)
                for c in marker_corners
            ]
            corners, ids, marker_corners, marker_ids = detector.detectBoard(
                gray, markerCorners=original_markers, markerIds=marker_ids,
            )
        count = 0 if ids is None else len(ids)
        markers = 0 if marker_ids is None else len(marker_ids)
        if corners is None or count < min_corners:
            return None, count, markers, scale, variant
        corners = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
        if not np.isfinite(corners).all():
            return None, 0, markers, scale, variant
        result = CharucoDetection(corners, np.asarray(ids, dtype=np.int32).reshape(-1),
                                 markers, scale, variant)
        return result, count, markers, scale, variant

    for scale in scales:
        if scale == 1.0:
            scaled = gray
        else:
            scaled = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        for variant in ("raw", "clahe", "clahe_strong"):
            image = scaled
            if variant != "raw":
                clip, tiles = (2., (8, 8)) if variant == "clahe" else (3., (6, 6))
                image = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles).apply(scaled)
            corners, ids, marker_corners, marker_ids = detector.detectBoard(image)
            corner_count = 0 if ids is None else len(ids)
            marker_count = 0 if marker_ids is None else len(marker_ids)
            # Full raw-board detection is already the maximum possible score.
            # Partial boards (including support-rod occlusion) still use every fallback.
            if fast_path and scale == 1.0 and variant == "raw" and corner_count == total:
                result = native_result(corners, ids, marker_corners, marker_ids, scale, variant)
                if result[0] is not None and result[1] == total:
                    return result
            candidates.append(
                (
                    corner_count,
                    marker_count,
                    -scale,
                    variant,
                    scale,
                    corners,
                    ids,
                    marker_corners,
                    marker_ids,
                )
            )

    best_result = None
    best_score = (-1, -1, -float("inf"))
    # Original-image localization may lose or recover support. Rank its actual
    # native results, preserving earlier valid partial detections in either case.
    for candidate in sorted(candidates, key=lambda item: item[:3], reverse=True):
        _, _, _, variant, scale, corners, ids, marker_corners, marker_ids = candidate
        if marker_ids is None:
            result = (None, 0, 0, scale, variant)
        else:
            result = native_result(corners, ids, marker_corners, marker_ids, scale, variant)
        score = (result[1], result[2], -scale)
        if score > best_score:
            best_result, best_score = result, score
        if result[0] is not None and result[1] == total:
            return result
    return best_result
