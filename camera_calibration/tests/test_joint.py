"""Joint stereo bundle adjustment against known synthetic geometry."""

import numpy as np
import pytest
from synthetic import observations

from stereo_calibration.calibration import fit
from stereo_calibration.config import DEFAULT_BOARD
from stereo_calibration.joint import refine_stereo


def partial(views):
    """Unequal, partially occluded per-eye corner sets; hidden corners are absent."""
    for i, view in enumerate(views):
        left = np.arange(len(view.left_ids)) >= (i % 6)
        right = np.arange(len(view.right_ids)) < (len(view.right_ids) - i % 5)
        view.left_ids, view.left_points = view.left_ids[left], view.left_points[left]
        view.right_ids, view.right_points = view.right_ids[right], view.right_points[right]
    return views


def pairs(views):
    return [((v.left_ids, v.left_points), (v.right_ids, v.right_points)) for v in views]


@pytest.mark.parametrize("lens_model", ["fisheye", "pinhole", "rational"])
def test_recovers_known_geometry_from_inconsistent_seed(lens_model):
    board, views, K, D, R, T = observations(16, lens_model=lens_model, board=DEFAULT_BOARD)
    views = partial(views)
    objects = board.create().getChessboardCorners().astype(np.float64)
    # Mutually inconsistent seeds, as from two independent mono fits.
    K1, K2 = K.copy(), K.copy()
    K1[0, 0] *= 1.01
    K2[1, 1] *= 0.99
    K2[0, 2] += 3
    D2 = D.copy()
    D2[0] += 0.002
    (A, a, B, b, rotation, translation), summary = refine_stereo(
        pairs(views), objects, (1280, 720), K1, D.copy(), K2, D2, R, T + [0.5, 0.2, 0],
        lens_model=lens_model,
    )
    assert summary["after_rms_px"] < 1e-5 < summary["before_rms_px"]
    for matrix in (A, B):
        np.testing.assert_allclose(matrix, K, atol=1e-3)
    if lens_model != "rational":
        # Rational numerator/denominator terms are not individually identifiable.
        assert summary["converged"]
        for distortion in (a, b):
            np.testing.assert_allclose(distortion.ravel(), D, atol=1e-5)
    np.testing.assert_allclose(rotation, R, atol=1e-7)
    np.testing.assert_allclose(translation.ravel(), T, atol=1e-5)


@pytest.mark.parametrize("lens_model", ["fisheye", "pinhole"])
def test_fit_applies_joint_refinement_with_unequal_points(lens_model):
    board, views, K, _, _, T = observations(16, lens_model=lens_model, board=DEFAULT_BOARD)
    model, diagnostics = fit(partial(views), board, lens_model=lens_model)
    joint = diagnostics["joint_refinement"]
    assert joint["applied"], joint
    assert diagnostics["stereo_solver"] == "joint_stereo_bundle_adjustment_all_retained_points"
    assert max(model.rms) < 1e-5
    support = diagnostics["wide_angle_support"]
    assert set(support["left"]) == {"upper-left", "upper-right", "lower-left", "lower-right"}
    assert all(isinstance(v, int) and v >= 0 for eye in ("left", "right")
               for v in support[eye].values())
    np.testing.assert_allclose(model.K2, K, atol=1e-3)
    np.testing.assert_allclose(model.T.ravel(), T, atol=1e-3)


def test_explicit_intrinsics_are_not_refined():
    board, views, K, D, _, _ = observations(8, board=DEFAULT_BOARD)
    supplied = ((K * [[1.001], [1], [1]]).copy(), D.reshape(-1, 1).copy())
    model, diagnostics = fit(views, board, intrinsics=[supplied, supplied])
    assert not diagnostics["joint_refinement"]["applied"]
    np.testing.assert_array_equal(model.K1, supplied[0])


def test_rejects_malformed_and_mismatched_input():
    board, views, K, D, R, T = observations(4, board=DEFAULT_BOARD)
    objects = board.create().getChessboardCorners().astype(np.float64)
    good = pairs(views)
    with pytest.raises(ValueError, match="distortion"):
        refine_stereo(good, objects, (1280, 720), K, D, K, np.r_[D, 0.0], R, T)
    with pytest.raises(ValueError, match="pinhole"):
        refine_stereo(good, objects, (1280, 720), K, D, K, D, R, T, lens_model="pinhole")
    broken = list(good)
    (ids, pixels), right = broken[0]
    broken[0] = ((ids, pixels[:-1]), right)
    with pytest.raises(ValueError, match="every corner"):
        refine_stereo(broken, objects, (1280, 720), K, D, K, D, R, T)
    nan = pixels.copy()
    nan[0] = np.nan
    broken[0] = ((ids, nan), right)
    with pytest.raises(ValueError, match="finite"):
        refine_stereo(broken, objects, (1280, 720), K, D, K, D, R, T)
    broken[0] = ((ids[:3], pixels[:3]), right)
    with pytest.raises(ValueError, match="four corners"):
        refine_stereo(broken, objects, (1280, 720), K, D, K, D, R, T)
    with pytest.raises(ValueError, match="at least one"):
        refine_stereo([], objects, (1280, 720), K, D, K, D, R, T)
