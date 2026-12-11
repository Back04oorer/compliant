"""Blur gate at capture and robust millimetre board consistency."""

import cv2
import numpy as np
from synthetic import observations

from stereo_calibration.camera import Frame
from stereo_calibration.config import DEFAULT_BOARD, BoardConfig, CameraConfig
from stereo_calibration.controller import Controller
from stereo_calibration.detection import (
    CORNER_SPREAD_LIMIT_PX,
    blurred_eyes,
    corner_spread,
    detect_charuco_robust,
)
from stereo_calibration.physical import OUTLIER_CORNER_MM, board_fit, physical_report


def stereo_frame(board, blur=0.0):
    pattern = board.create().generateImage((440, 320))
    eye = np.full((720, 1280), 255, dtype=np.uint8)
    eye[200:520, 420:860] = pattern
    if blur:
        eye = cv2.GaussianBlur(eye, (0, 0), blur)
    return cv2.cvtColor(np.hstack([eye, eye]), cv2.COLOR_GRAY2BGR)


def test_corner_spread_measures_blur_independently_of_contrast():
    board = DEFAULT_BOARD.create()
    sharp = board.generateImage((740, 540), marginSize=20)
    corners = detect_charuco_robust(sharp, board)[0].corners
    assert np.median(corner_spread(sharp, corners)) < 0.1
    low_contrast = (sharp.astype(float) * 0.3 + 90).astype(np.uint8)
    assert np.median(corner_spread(low_contrast, corners)) < 0.1
    blurred = cv2.GaussianBlur(sharp, (0, 0), 6)
    assert np.median(corner_spread(blurred, corners)) > CORNER_SPREAD_LIMIT_PX
    motion = cv2.filter2D(sharp, -1, np.full((1, 15), 1 / 15))
    assert np.median(corner_spread(motion, corners)) > CORNER_SPREAD_LIMIT_PX
    assert corner_spread(sharp, np.empty((0, 2))).size == 0
    assert blurred_eyes([{"corner_spread_median_px": 0.2}, {"corner_spread_median_px": 1.4}]) == [
        ("right", 1.4)]
    # Older recorded quality has no measurement: it is never treated as blurred.
    assert blurred_eyes([{"sharpness": 10}, {}]) == []


def test_blurred_view_never_starts_a_hold_or_a_capture(tmp_path, monkeypatch):
    board = BoardConfig()
    controller = Controller(board, CameraConfig(), output=tmp_path)
    try:
        sharp = stereo_frame(board)
        controller.process(Frame(0, 0, sharp))
        quality = controller.details
        assert all(q["corner_spread_median_px"] < CORNER_SPREAD_LIMIT_PX for q in quality)
        assert len(quality[0]["corner_spread_px"]) == quality[0]["corners"]
        controller._command("start", {})
        detect = controller.detector.observe

        def blurred(frame, swap=False, *, full=True):
            observation, quality = detect(frame, swap, full=full)
            for item in quality:
                item["corner_spread_median_px"] = CORNER_SPREAD_LIMIT_PX + 0.5
            return observation, quality

        monkeypatch.setattr(controller.detector, "observe", blurred)
        for i in range(1, 7):
            controller.process(Frame(i, i * 0.5, sharp))
            assert controller.hold_progress == 0
        assert "blurred" in controller.message and "Nothing is captured" in controller.message
        assert controller.session.captures("training") == []

        # Sharp live frames, but the full-resolution check of the held frame is blurred.
        def blurred_check(frame, swap=False, *, full=True):
            return (blurred if full else detect)(frame, swap, full=full)

        monkeypatch.setattr(controller.detector, "observe", blurred_check)
        for i in range(7, 13):
            controller.process(Frame(i, i * 0.5, sharp))
        assert controller.session.captures("training") == []
        monkeypatch.setattr(controller.detector, "observe", detect)
        for i in range(13, 19):
            controller.process(Frame(i, i * 0.5, sharp))
        assert len(controller.session.captures("training")) == 1
        saved = controller.session.captures("training")[0]["quality"]
        assert all("corner_spread_median_px" in q for q in saved)
    finally:
        controller.close()


def test_board_consistency_is_robust_to_a_single_poorly_localized_corner():
    board, views, K, D, R, T = observations(1)
    from stereo_calibration.calibration import Calibration
    from stereo_calibration.rectification import horizontal_rectification
    model = Calibration((1280, 720), K, D.reshape(-1, 1), K, D.reshape(-1, 1), R, T.reshape(3, 1),
                        *horizontal_rectification(K, D, K, D, (1280, 720), R, T), (0, 0, 0))
    objects = board.create().getChessboardCorners().astype(float)
    scale, residual = board_fit(objects * 1.01 + [5, 7, 300], objects)
    assert abs(scale - 1.01) < 1e-9 and residual.max() < 1e-9
    exact = physical_report(views, model, board)["views"][0]
    assert exact["length_median_abs_mm"] < 1e-6 and abs(exact["scale_error_percent"]) < 1e-6
    assert exact["outlier_corners"] == []
    view = views[0]
    view.left_points[10, 0] += 4.0  # One corner mislocated horizontally in one eye.
    report = physical_report([view], model, board)["views"][0]
    assert report["length_rms_mm"] > 5 * report["length_median_abs_mm"]
    assert [c["id"] for c in report["outlier_corners"]] == [int(view.left_ids[10])]
    assert report["outlier_corners"][0]["offset_mm"] > OUTLIER_CORNER_MM


def test_board_size_drift_between_training_and_checks_is_flagged(tmp_path):
    from stereo_calibration.calibration import Calibration
    from stereo_calibration.physical import SIZE_DRIFT_MIN_CHECKS, size_consistency
    from stereo_calibration.rectification import horizontal_rectification
    from stereo_calibration.session import Session, fit_snapshot

    board, training, K, D, R, T = observations(16, seed=3)
    model = Calibration((1280, 720), K, D.reshape(-1, 1), K, D.reshape(-1, 1), R, T.reshape(3, 1),
                        *horizontal_rectification(K, D, K, D, (1280, 720), R, T), (0, 0, 0))
    same = observations(8, seed=11)[1]
    smaller_board = BoardConfig(square_mm=board.square_mm * 0.99, marker_mm=board.marker_mm * 0.99)
    shrunk = observations(8, seed=11, board=smaller_board)[1]  # Measured as the nominal board.
    ok = size_consistency(training, same, model, board)
    assert not ok["warning"] and abs(ok["difference_percent"]) < 0.01
    drift = size_consistency(training, shrunk, model, board)
    assert drift["warning"] and drift["difference_percent"] < -0.9
    assert "smaller in the checks than in training" in drift["message"]
    early = size_consistency(training, shrunk[:SIZE_DRIFT_MIN_CHECKS - 1], model, board)
    assert not early["warning"] and "Not enough" in early["message"]

    session = Session.create(tmp_path / "drift", board, CameraConfig())
    frame = np.zeros((720, 2560, 3), np.uint8)
    for i, view in enumerate(training):
        session.append(frame, view, role="training", frame_id=i, goals=[], signature=None,
                       quality=[])
    session.accept_fit(fit_snapshot(session.training_snapshot(), assess_stability=False))
    for i, view in enumerate(shrunk):
        session.append(frame, view, role="validation", frame_id=100 + i, goals=[],
                       signature=None, quality=[])
    report = session.validate()
    assert report["size_consistency"]["warning"]
    assert report["size_consistency"]["checks"] == len(shrunk)
    session.close()
