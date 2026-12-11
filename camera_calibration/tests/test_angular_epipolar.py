"""The angular epipolar diagnostic agrees with rectification centrally and is not magnified."""

import numpy as np
from synthetic import observations

from stereo_calibration.calibration import Calibration
from stereo_calibration.config import DEFAULT_BOARD
from stereo_calibration.observations import Observation
from stereo_calibration.rectification import horizontal_rectification
from stereo_calibration.validation import epipolar_angles, rectified_errors, view_metrics


def known_model(K, D, R, T):
    T = T.reshape(3, 1)
    return Calibration((1280, 720), K, D.reshape(-1, 1), K, D.reshape(-1, 1), R, T,
                       *horizontal_rectification(K, D, K, D, (1280, 720), R, T), (0, 0, 0))


def test_angular_diagnostic_is_zero_central_equal_and_not_magnified():
    board, views, K, D, R, T = observations(12, board=DEFAULT_BOARD)
    model = known_model(K, D, R, T)
    for view in views:
        assert np.max(np.abs(epipolar_angles(view, model))) < 1e-6
        metrics = view_metrics(view, model, board)
        assert metrics["passed"] and metrics["rectified"]["angular"]["p95_px"] < 1e-6
    # A known one-pixel vertical shift of the right corners.
    ids = np.arange(24)
    for centre, compare in (((640, 360), "equal"), ((1050, 560), "smaller")):
        grid = np.array([[x, y] for y in range(-15, 16, 10) for x in range(-25, 26, 10)], float)
        left = grid[:24] + centre
        shifted = Observation("shift", (1280, 720), ids, left, ids.copy(), left + [0, 1.0])
        same = Observation("same", (1280, 720), ids, left, ids.copy(), left)
        angular = epipolar_angles(shifted, model) - epipolar_angles(same, model)
        rectified = rectified_errors(shifted, model)[1] - rectified_errors(same, model)[1]
        assert np.all(np.sign(angular) == np.sign(rectified))
        if compare == "equal":
            np.testing.assert_allclose(angular, rectified, rtol=0.05)
        else:
            assert np.median(np.abs(rectified)) > 2 * np.median(np.abs(angular))


def test_acceptance_metric_follows_the_candidate_policy(tmp_path):
    import pytest
    from synthetic import regional_observations

    from stereo_calibration.config import CameraConfig
    from stereo_calibration.session import Session, fit_snapshot
    from stereo_calibration.verification import LEGACY_POLICY, VERIFICATION_POLICY

    board, training, K, D, R, T = observations(12)
    model = known_model(K, D, R, T)
    regional = regional_observations(board, K, D, R, T)
    corner = regional[1]  # upper-left: perspective rectification magnifies here
    corner.right_points = corner.right_points + [0, 0.5]
    centre = regional[0]
    centre.right_points = centre.right_points + [0, 0.5]
    for view in (corner, centre):
        angle = view_metrics(view, model, board)
        persp = view_metrics(view, model, board, acceptance="perspective_rectified")
        assert angle["acceptance_metric"] == "equal_angle"
        assert angle["median_px"] == angle["rectified"]["angular"]["median_px"]
        assert persp["median_px"] == persp["rectified"]["all"]["median_px"]
        # Both runs report the same underlying measurements.
        assert angle["rectified"] == {**persp["rectified"], "angular": angle["rectified"]["angular"]}
    assert view_metrics(centre, model, board)["median_px"] == pytest.approx(
        view_metrics(centre, model, board, acceptance="perspective_rectified")["median_px"], rel=0.06)
    assert (view_metrics(corner, model, board, acceptance="perspective_rectified")["median_px"]
            > 1.2 * view_metrics(corner, model, board)["median_px"])
    with pytest.raises(ValueError, match="acceptance"):
        view_metrics(centre, model, board, acceptance="cropped")

    session = Session.create(tmp_path / "policy", board, CameraConfig())
    frame = np.zeros((720, 2560, 3), np.uint8)
    for i, view in enumerate(training):
        session.append(frame, view, role="training", frame_id=i, goals=[], signature=None, quality=[])
    session.accept_fit(fit_snapshot(session.training_snapshot(), assess_stability=False))
    assert session.candidate["verification_policy"] == VERIFICATION_POLICY
    session.append(frame, regional[1], role="validation", frame_id=99, goals=["check-upper-left"],
                   signature=None, quality=[], region="check-upper-left")
    report = session.validate()
    assert report["verification_policy"] == VERIFICATION_POLICY
    assert report["acceptance_metric"] == "equal_angle"
    assert {v["acceptance_metric"] for v in report["validation_views"]} == {"equal_angle"}
    # A candidate created under the earlier policy is never re-scored under the new one.
    for policy in (LEGACY_POLICY, None):
        session.candidate["verification_policy"] = policy
        report = session.validate()
        assert report["verification_policy"] == LEGACY_POLICY
        assert report["acceptance_metric"] == "perspective_rectified"
    session.close()
