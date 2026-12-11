"""Known geometry, model identity and obstruction regressions."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from synthetic import observations

from stereo_calibration.artifacts import load_intrinsic, load_stereo
from stereo_calibration.boards import pdf
from stereo_calibration.calibration import export, fit
from stereo_calibration.config import BOARD_DATA, DEFAULT_BOARD
from stereo_calibration.detection import detect_charuco_robust
from stereo_calibration.lenses import check_lens, normalized_points
from stereo_calibration.observations import Observation, usable
from stereo_calibration.physical import physical_report
from stereo_calibration.validation import evaluate


@pytest.mark.parametrize("lens_model", ["fisheye", "pinhole"])
def test_known_partial_geometry_uses_every_retained_corner(lens_model, tmp_path):
    board, views, K, D, R, T = observations(20, lens_model=lens_model, board=DEFAULT_BOARD)
    for i, view in enumerate(views):
        # Two different occlusions with variable counts. Hidden corners have no observations.
        left = np.arange(len(view.left_ids)) >= (i % 6)
        right = np.arange(len(view.right_ids)) < (len(view.right_ids) - i % 5)
        view.left_ids, view.left_points = view.left_ids[left], view.left_points[left]
        view.right_ids, view.right_points = view.right_ids[right], view.right_points[right]
    model, diagnostics = fit(views[:16], board, lens_model=lens_model)
    np.testing.assert_allclose(model.K1, K, atol=0.01)
    np.testing.assert_allclose(model.D1.ravel(), D, atol=0.002)
    np.testing.assert_allclose(model.R, R, atol=1e-5)
    np.testing.assert_allclose(model.T.ravel(), T, atol=0.01)
    assert diagnostics["stereo_points_per_eye"] == [
        [len(v.left_ids), len(v.right_ids)] for v in views[:16]
    ]
    report = evaluate(views[16:], model, board, goals_complete=True)
    assert report["passed"]
    assert not report["physical_accuracy_verified"]
    physical = physical_report(views[16:], model, board)
    assert max(v["length_rms_mm"] for v in physical["views"]) < 0.01
    export(model, tmp_path)
    assert load_stereo(tmp_path / "stereo_params.npz").lens_model == lens_model
    assert load_intrinsic(tmp_path / f"left_{lens_model}.npz").lens_model == lens_model
    with pytest.raises(ValueError, match="mismatch"):
        load_intrinsic(
            tmp_path / f"left_{lens_model}.npz",
            lens_model="pinhole" if lens_model == "fisheye" else "fisheye",
        )


def test_exact_default_reference_pdf_and_modern_board():
    document = pdf(DEFAULT_BOARD)
    assert document == (BOARD_DATA / "stereo-charuco-7x5-38-a4-v1_A4.pdf").read_bytes()
    assert (
        hashlib.sha256(document).hexdigest()
        == "e79c7e6a9fe53c4b98ff3b6a79ce2735e70c3fcd00b5b5032002f3fbaf13315b"
    )
    assert (
        DEFAULT_BOARD.columns,
        DEFAULT_BOARD.rows,
        DEFAULT_BOARD.square_mm,
        DEFAULT_BOARD.marker_mm,
        DEFAULT_BOARD.dictionary,
        DEFAULT_BOARD.legacy,
    ) == (7, 5, 38.0, 30.0, "DICT_APRILTAG_25h9", False)


def test_rod_occlusion_retains_only_observed_corners():
    board = DEFAULT_BOARD.create()
    gray = board.generateImage((740, 540), marginSize=20)
    full = detect_charuco_robust(gray, board)[0]
    blocked = gray.copy()
    blocked[:, 130:155] = 25
    partial = detect_charuco_robust(blocked, board)[0]
    assert 12 <= len(partial.ids) < len(full.ids) == 24
    assert set(partial.ids).issubset(full.ids)
    _, a, b = np.intersect1d(full.ids, partial.ids, return_indices=True)
    np.testing.assert_allclose(full.corners[a], partial.corners[b], atol=0.15)
    points = partial.corners.reshape(-1, 2)
    view = Observation("rod", (740, 540), partial.ids, points, partial.ids.copy(), points.copy())
    assert usable(view, DEFAULT_BOARD)[0]
    severe = copy.deepcopy(view)
    severe.right_ids, severe.right_points = severe.right_ids[:8], severe.right_points[:8]
    valid, reason = usable(severe, DEFAULT_BOARD)
    assert not valid and "support rod" in reason
    # A missing board is never reconstructed from prior frames.
    assert detect_charuco_robust(np.full_like(gray, 25), board)[0] is None


@pytest.mark.parametrize("kind", ["duplicate", "fractional", "out_of_range", "nan", "collinear"])
def test_bad_correspondences_do_not_enter_fitting(kind):
    board, views, *_ = observations(3)
    view = views[0]
    if kind == "duplicate":
        view.left_ids[1] = view.left_ids[0]
    elif kind == "fractional":
        value = view.to_dict()
        value["left_ids"][0] = 0.5
        view = Observation.from_dict(value)
    elif kind == "out_of_range":
        view.left_ids[-1] = 1000
    elif kind == "nan":
        view.right_points[1] = np.nan
    else:
        for eye in ("left", "right"):
            setattr(view, f"{eye}_ids", getattr(view, f"{eye}_ids")[:10])
            setattr(view, f"{eye}_points", getattr(view, f"{eye}_points")[:10])
    assert not usable(view, board, minimum=4)[0]


def test_untagged_intrinsics_require_explicit_model(tmp_path):
    _, _, K, D, *_ = observations(3)
    path = tmp_path / "legacy.npz"
    np.savez(path, mtx=K, dist=D, image_size=(1280, 720))
    with pytest.raises(ValueError, match="explicitly"):
        load_intrinsic(path)
    assert load_intrinsic(path, lens_model="fisheye").lens_model == "fisheye"
    np.savez(path, mtx=K, dist=D, image_size=(1280.5, 720))
    with pytest.raises(ValueError, match="image size"):
        load_intrinsic(path, lens_model="fisheye")


def test_folded_distortion_and_bad_rotations_fail():
    board, views, K, _, *_ = observations(9)
    with pytest.raises(ValueError, match="folds"):
        check_lens(K, np.array([-1.0, 0, 0, 0]), (1280, 720), "fisheye")
    model, _ = fit(views, board)
    model.R[0] *= -1
    with pytest.raises(ValueError, match="rotation"):
        model.check()


def test_failed_inverse_is_not_a_usable_ray():
    K = np.eye(3)
    with pytest.raises(ValueError, match="undistort|converge"):
        normalized_points([[1000.0, 1000.0]], K, np.array([-1.0, 0, 0, 0]))


def test_independent_reference_reports_error_without_global_accuracy_claim():
    board, views, *_ = observations(9)
    model, _ = fit(views, board)
    reference = {
        "capture_id": views[0].name,
        "corner_ids": [0, 1],
        "length_mm": 20.4,
        "uncertainty_mm": 0.1,
        "source": "Independent caliper measurement",
    }
    report = physical_report(views, model, board, [reference])
    result = report["independent_references"][0]
    assert result["error_mm"] == pytest.approx(-0.4, abs=0.001)
    assert not result["within_reference_uncertainty"]
    assert not report["physical_accuracy_verified"]
    assert report["repeated_length_std_median_mm"] < 0.001
    json.dumps(report, allow_nan=False)


def test_rational_model_is_explicit_and_recovers_stereo_geometry():
    board, views, _, _, R, T = observations(25, lens_model="rational", board=DEFAULT_BOARD)
    model, _ = fit(views[:20], board, lens_model="rational")
    assert model.lens_model == "rational" and model.D1.size == model.D2.size == 8
    np.testing.assert_allclose(model.R, R, atol=1e-5)
    np.testing.assert_allclose(model.T.ravel(), T, atol=0.01)
    assert evaluate(views[20:], model, board, goals_complete=True)["passed"]


def test_fixed_external_intrinsics_report_observed_rms_not_imported_rms():
    board, views, K, D, *_ = observations(9)
    random = np.random.default_rng(0)
    for view in views:
        view.left_points += random.normal(0, 0.1, view.left_points.shape)
        view.right_points += random.normal(0, 0.1, view.right_points.shape)
    model, _ = fit(views, board, intrinsics=[(K, D, 0.0), (K, D, 999.0)])
    np.testing.assert_array_equal(model.K1, K)
    assert 0.05 < model.rms[0] < 0.2
    assert 0.05 < model.rms[1] < 0.2


def test_v1_session_retains_historical_board_and_fisheye_model(tmp_path):
    from stereo_calibration.config import BoardConfig, CameraConfig
    from stereo_calibration.session import Session

    path = tmp_path / "legacy"
    session = Session.create(path, BoardConfig(), CameraConfig())
    session.close()
    data = json.loads((path / "session.json").read_text())
    assert data["version"] == 3
    data["version"] = 1
    del data["camera"]["lens_model"]
    (path / "session.json").write_text(json.dumps(data))
    before = (path / "session.json").read_bytes()
    with pytest.raises(ValueError, match="needs upgrading"):
        Session(path, readonly=True)
    from stereo_calibration.upgrade import upgrade_session
    upgrade = upgrade_session(path)
    assert (path.parent / Path(upgrade["backup"]) / "session.json").read_bytes() == before
    legacy = Session(path, readonly=True)
    assert legacy.board.columns == 11 and legacy.board.square_mm == 20
    assert legacy.camera.lens_model == "fisheye"
    legacy.close()
    assert json.loads((path / "session.json").read_text())["version"] == 3
