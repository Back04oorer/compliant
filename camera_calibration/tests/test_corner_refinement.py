"""Known-geometry and recorded-image checks for native OpenCV corner refinement."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from stereo_calibration.config import BoardConfig
from stereo_calibration.detection import (
    detect_charuco_robust,
    setup_charuco_detector,
)


@pytest.mark.parametrize("scales", [(1.0, 1.5, 2.0), (1.5,)])
def test_opencv_recommended_marker_policy_preserves_subpixel_charuco_accuracy(scales):
    board = BoardConfig(columns=4, rows=5, square_mm=25, marker_mm=20).create()
    detector = setup_charuco_detector(board)
    assert detector.getDetectorParameters().cornerRefinementMethod == cv2.aruco.CORNER_REFINE_NONE
    image = board.generateImage((400, 500))
    H = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [399, 0], [399, 499], [0, 499]]),
        np.float32([[80, 60], [530, 100], [500, 520], [120, 550]]),
    )
    warped = cv2.warpPerspective(image, H, (640, 600), borderValue=180)
    warped = cv2.GaussianBlur(warped, (3, 3), 0.5)
    result, *_ = detect_charuco_robust(warped, board, detector, scales=scales)
    assert result is not None and len(result.ids) == 12
    # The pixel boundary lies between the last black and first white pixel.
    original = board.getChessboardCorners()[result.ids, :2] * 4 - 0.5
    expected = cv2.perspectiveTransform(original.reshape(-1, 1, 2), H)
    error = np.linalg.norm(result.corners - expected, axis=2)
    assert np.sqrt(np.mean(error**2)) < 0.2
    assert error.max() < 0.35


def test_skewed_known_geometry_uses_native_localization():
    fixtures = Path(__file__).parent / "data"
    record = json.loads((fixtures / "charuco_skewed_known_geometry.json").read_text())
    gray = cv2.imread(
        str(fixtures / "charuco_skewed_known_geometry.png"), cv2.IMREAD_GRAYSCALE
    )
    board = BoardConfig(**record["board"]).create()
    truth = np.asarray(record["truth"]) - record["origin"]

    detection, *_ = detect_charuco_robust(gray, board)

    assert detection is not None
    np.testing.assert_array_equal(detection.ids, np.arange(24))
    error = np.linalg.norm(detection.corners.reshape(-1, 2) - truth[detection.ids], axis=1)
    # The old tight postpass has 0.582px RMS and moves a true corner by 2.254px.
    # Doubling the renderer's supersampling reproduces that failure (2.269px).
    assert np.sqrt(np.mean(error**2)) < 0.2
    assert error.max() < 0.4


def test_recorded_native_edge_corners_stay_at_the_visible_junctions():
    fixtures = Path(__file__).parent / "data"
    record = json.loads((fixtures / "charuco_native_edge.json").read_text())
    gray = cv2.imread(str(fixtures / "charuco_native_edge.png"), cv2.IMREAD_GRAYSCALE)
    board = BoardConfig(**record["board"]).create()

    detection, *_ = detect_charuco_robust(gray, board, min_corners=4)

    assert detection is not None
    assert len(detection.ids) == 8  # This recorded crop contains a partial board.
    for corner_id, (low, high) in record["junction_regions"].items():
        index = np.flatnonzero(detection.ids == int(corner_id))
        assert len(index) == 1
        point = detection.corners[index[0], 0] + record["origin"]
        # Coarse visible regions, not claimed subpixel truth. The old native3
        # postpass pulls both measurements outside their corresponding regions.
        assert np.all(point >= low) and np.all(point <= high)


def small_blurred_board(sigma, angle):
    # Render from known geometry, not from fitted calibration residuals. The
    # projective transform gives approximately 20px squares, like table captures.
    board = BoardConfig(
        columns=7, rows=5, square_mm=38, marker_mm=30,
        dictionary="DICT_APRILTAG_25h9", legacy=False,
    ).create()
    transform = np.array([
        [-0.6880727221, 0.0260282088, 384.50748557],
        [-0.1373046481, -0.5794072319, 294.90507277],
        [-0.0006327278, 0.0000787956, 1.0],
    ])
    rotate = np.eye(3)
    rotate[:2] = cv2.getRotationMatrix2D((320, 240), angle, 1.0)
    transform = rotate @ transform
    objects = board.getChessboardCorners()[:, :2].astype(np.float64)
    truth = cv2.perspectiveTransform(objects[:, None, :], transform)
    # Source pixel centres and downsampled pixel centres both need half-pixel
    # offsets. Supersampling separates renderer raster error from detector error.
    source_to_board = np.array([[38 / 256, 0, 38 / 512],
                                [0, 38 / 256, 38 / 512], [0, 0, 1]])
    supersample = np.array([[4, 0, 1.5], [0, 4, 1.5], [0, 0, 1]])
    source = board.generateImage((7 * 256, 5 * 256))
    high = cv2.warpPerspective(
        source, supersample @ transform @ source_to_board, (640 * 4, 480 * 4),
        flags=cv2.INTER_LINEAR, borderValue=200,
    )
    high = cv2.GaussianBlur(high, (0, 0), sigma * 4)
    gray = cv2.resize(high, (640, 480), interpolation=cv2.INTER_AREA)
    gray = (35 + 0.60 * gray).astype(np.uint8)

    return board, gray, truth


class NativeCalls:
    """Record actual OpenCV output before the application can change it."""

    def __init__(self, gray, board):
        self.gray = gray
        self.detector = setup_charuco_detector(board)
        self.original_results = []

    def detectBoard(self, image, **kwargs):
        result = self.detector.detectBoard(image, **kwargs)
        if image is self.gray:
            self.original_results.append(
                tuple(None if v is None else v.copy() for v in result[:2])
            )
        return result


@pytest.mark.parametrize("sigma,angle", [(0.5, 0), (1.3, 0), (1.3, 90), (1.3, 180)])
@pytest.mark.parametrize("scales", [(1.0, 1.5, 2.0), (2.0,)])
def test_small_board_returns_unmodified_native_original_image_measurements(sigma, angle, scales):
    board, gray, _ = small_blurred_board(sigma, angle)
    native = NativeCalls(gray, board)
    detection, *_ = detect_charuco_robust(gray, board, native, scales=scales)
    assert detection is not None and len(detection.ids) >= 12
    assert any(
        corners is not None
        and np.array_equal(detection.corners, corners.reshape(-1, 1, 2))
        and np.array_equal(detection.ids, ids.reshape(-1))
        for corners, ids in native.original_results
    )


def test_native_relocalization_keeps_an_earlier_valid_partial_board():
    board = BoardConfig(columns=7, rows=5).create()
    gray = np.full((120, 160), 128, dtype=np.uint8)
    markers = (np.float32([[[20, 20], [30, 20], [30, 30], [20, 30]]]),)

    class NativeSupportChanges:
        def detectBoard(self, image, **kwargs):
            # Transformed evidence suggests 20 corners, but native original-
            # image localization supports only nine. The raw view has 12.
            count = 9 if kwargs else 12 if image is gray else 20
            corners = np.float32([[20 + i % 6 * 10, 20 + i // 6 * 10]
                                  for i in range(count)])
            return corners, np.arange(count, dtype=np.int32), markers, np.array([0])

    detection, *_ = detect_charuco_robust(
        gray, board, NativeSupportChanges(), scales=(1.0,),
    )
    assert detection is not None
    np.testing.assert_array_equal(detection.ids, np.arange(12))
    assert detection.variant == "raw"


@pytest.mark.xfail(
    strict=True,
    reason="OpenCV 5.0 native ChArUco exceeds the retained small/blurred-target accuracy target; "
           "see docs/native-opencv-transition-20261103.md. No custom refinement is applied.",
)
@pytest.mark.parametrize("sigma,angle", [(0.5, 0), (1.3, 0), (1.3, 90), (1.3, 180)])
@pytest.mark.parametrize("scales", [(1.0, 1.5, 2.0), (2.0,)])
def test_small_blurred_board_preserves_known_corner_geometry(sigma, angle, scales):
    board, gray, truth = small_blurred_board(sigma, angle)
    detection, *_ = detect_charuco_robust(gray, board, scales=scales)

    assert detection is not None
    assert len(detection.ids) >= 12  # Partial visibility/detection remains supported.
    error = np.linalg.norm(detection.corners - truth[detection.ids], axis=2)
    assert np.sqrt(np.mean(error**2)) < 0.2
    assert error.max() < 0.4
