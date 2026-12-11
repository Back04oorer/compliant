"""A fisheye model must be fold-free where data qualifies it, not in unmeasured extrapolation."""

import math

import numpy as np
import pytest
from synthetic import observations

from stereo_calibration.calibration import Calibration, fit
from stereo_calibration.controller import CUE_HOLD_SECONDS, Controller
from stereo_calibration.lenses import QUALIFIED_MARGIN_DEG, check_lens, qualified_angle_deg

K = np.array([[580.0, 0, 960], [0, 580.0, 600], [0, 0, 1]])
# theta_d = theta (1 - 0.01 theta^8): it bends back at 77.4 deg (derivative 1 - 0.09 theta^8).
FOLDING = np.array([[0.0], [0.0], [0.0], [-0.01]])
FOLD_DEG = math.degrees((1 / 0.09) ** (1 / 8))


def pixels_at(*degrees):
    theta = np.radians(degrees)
    radius = K[0, 0] * theta * (1 - 0.01 * theta**8)
    return np.column_stack([K[0, 2] + radius, np.full_like(radius, K[1, 2])])


def test_fold_beyond_the_data_is_extrapolation_not_a_defect():
    assert 77 < FOLD_DEG < 78
    with pytest.raises(ValueError, match="folds"):
        check_lens(K, FOLDING, (1920, 1200), "fisheye")  # Whole hemisphere: legacy rule.
    limit = qualified_angle_deg(K, FOLDING, pixels_at(10, 35, 50))
    assert abs(limit - (50 + QUALIFIED_MARGIN_DEG)) < 0.05
    check_lens(K, FOLDING, (1920, 1200), "fisheye", limit)  # Data to 50 deg: no fold there.
    # Data near the fold qualifies a domain that includes it: rejected.
    near = qualified_angle_deg(K, FOLDING, pixels_at(20, 75))
    with pytest.raises(ValueError, match="folds"):
        check_lens(K, FOLDING, (1920, 1200), "fisheye", near)
    # A corner past the fold's peak cannot be inverted: the whole hemisphere is required.
    peak = K[0, 0] * math.radians(FOLD_DEG) * (1 - 0.01 * math.radians(FOLD_DEG) ** 8)
    beyond = np.array([[K[0, 2] + peak * 1.01, K[1, 2]]])
    assert qualified_angle_deg(K, FOLDING, beyond) == 90.0
    assert qualified_angle_deg(K, FOLDING, np.empty((0, 2))) == 90.0


def test_models_carry_their_qualified_domain_and_old_models_stay_strict():
    board, views, *_ = observations(10)
    model, diagnostics = fit(views, board)
    assert len(model.qualified_deg) == 2 and all(0 < v <= 90 for v in model.qualified_deg)
    assert diagnostics["qualified_deg"] == list(model.qualified_deg)
    assert Calibration.from_dict(model.to_dict()).qualified_deg == model.qualified_deg
    legacy = model.to_dict()
    legacy.pop("qualified_deg")
    assert Calibration.from_dict(legacy).qualified_deg is None  # 90 deg, as before.
    folded = dict(model.to_dict(), D1=FOLDING.tolist(), K1=K.tolist(), qualified_deg=None)
    with pytest.raises(ValueError, match="folds"):
        Calibration.from_dict(folded)
    pinhole_board, pinhole_views, *_ = observations(8, lens_model="pinhole")
    pinhole, _ = fit(pinhole_views, pinhole_board, lens_model="pinhole")
    assert pinhole.qualified_deg is None


def test_corrective_cues_hold_still_through_tremor(tmp_path):
    controller = Controller(output=tmp_path)
    try:
        tilt, farther = {"kind": "tilt", "edge": "top"}, {"kind": "distance", "direction": "farther"}
        assert controller.steady_cue("tilt-left", tilt, now=10.0) == tilt
        # Tremor crosses a threshold: the shown cue does not flip.
        assert controller.steady_cue("tilt-left", farther, now=10.4) == tilt
        assert controller.steady_cue("tilt-left", {"kind": "tilt", "edge": "left"}, now=11.0) == tilt
        # Ready (and other non-corrective cues) show at once.
        assert controller.steady_cue("tilt-left", {"kind": "ready"}, now=11.1) == {"kind": "ready"}
        # A new step shows its own cue immediately.
        assert controller.steady_cue("near", farther, now=11.2) == farther
        # After the hold, a different corrective cue replaces it.
        assert controller.steady_cue("near", tilt, now=11.2 + CUE_HOLD_SECONDS / 2) == farther
        assert controller.steady_cue("near", tilt, now=11.3 + CUE_HOLD_SECONDS) == tilt
    finally:
        controller.close()
