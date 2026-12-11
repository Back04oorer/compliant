"""Known-geometry pose accuracy and invalid inverse regressions."""

import cv2
import numpy as np
import pytest

from stereo_calibration.config import DEFAULT_BOARD
from stereo_calibration.poses import board_pose


@pytest.mark.parametrize("partial", [False, True])
def test_noisy_distant_fisheye_pose_recovers_known_geometry(partial):
    # Normalized-coordinate iterative PnP stopped early for this distant,
    # off-axis planar target. Use noisy synthetic pixels with independent truth,
    # including unequal visible IDs, rather than testing parity with a solver.
    objects = DEFAULT_BOARD.create().getChessboardCorners().astype(float)
    if partial:
        objects = objects[[i for i in range(len(objects)) if i not in (17, 23)]]
    objects = objects.reshape(-1, 1, 3)
    K = np.array([[470., 0, 670], [0, 472, 347], [0, 0, 1]])
    D = np.array([-.046, .024, -.023, .006])
    rotation = np.array([-.02, .06, 3.12])
    translation = np.array([-350., 90., 640.])
    truth = cv2.fisheye.projectPoints(objects, rotation, translation, K, D)[0]
    rng = np.random.default_rng(3520)
    position_errors, pixel_errors = [], []
    for _ in range(64):
        measured = truth + rng.normal(0, .2, truth.shape)
        r, t = board_pose(objects, measured, K, D)
        predicted = cv2.fisheye.projectPoints(objects, r, t, K, D)[0]
        position_errors.append(np.sum((t.ravel() - translation)**2))
        pixel_errors.extend(np.sum((predicted - truth)**2, axis=2).ravel())
    # Accuracy bounds for this controlled noise experiment, not physical-camera
    # guarantees. The previous wrapper gave 3.32/4.15 mm and .125/.147 px.
    assert np.sqrt(np.mean(position_errors)) < 2.0
    assert np.sqrt(np.mean(pixel_errors)) < .11


def test_pose_rejects_failed_fisheye_inverse():
    objects = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    with pytest.raises(ValueError, match="undistort|converge"):
        board_pose(objects, np.full((4, 2), 1000.), np.eye(3), np.array([-1., 0, 0, 0]))
