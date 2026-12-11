"""Exercise image decoding, detection, fitting and serialization together."""

import cv2
import numpy as np
import pytest

from stereo_calibration.artifacts import load_intrinsic, load_stereo
from stereo_calibration.config import DEFAULT_BOARD
from stereo_calibration.offline import fit_pairs, fit_single


def test_rendered_pinhole_images_fit_single_and_stereo(tmp_path):
    left, right = tmp_path / "left", tmp_path / "right"
    left.mkdir()
    right.mkdir()
    pattern = DEFAULT_BOARD.create().generateImage((1400, 1000))
    objects = np.array([[0, 0, 0], [266, 0, 0], [266, 190, 0], [0, 190, 0]], dtype=float)
    source = np.array([[-0.5, -0.5], [1399.5, -0.5], [1399.5, 999.5], [-0.5, 999.5]], np.float32)
    K = np.array([[700.0, 0, 640], [0, 695.0, 360], [0, 0, 1]])
    # Integrate over sensor pixels instead of sampling an aliased high-frequency
    # checker at one point. The half-pixel offset preserves the known projection.
    # Single-sample rendering biased BOTH detector versions by about 0.35px and
    # made this test's fitted distortion depend on renderer artifacts.
    supersample = np.array([[4, 0, 1.5], [0, 4, 1.5], [0, 0, 1]])
    random = np.random.default_rng(120)
    for i in range(24):
        r = random.uniform([-0.5, -0.6, -0.2], [0.5, 0.6, 0.2])
        t = random.uniform([-220, -140, 460], [80, 0, 820])
        for directory, shift in ((left, 0), (right, -60)):
            corners = cv2.projectPoints(objects, r, t + [shift, 0, 0], K, np.zeros(5))[0]
            transform = cv2.getPerspectiveTransform(
                source, corners.reshape(4, 2).astype(np.float32)
            )
            high = cv2.warpPerspective(
                pattern, supersample @ transform, (1280 * 4, 720 * 4), borderValue=255
            )
            image = cv2.resize(high, (1280, 720), interpolation=cv2.INTER_AREA)
            assert cv2.imwrite(str(directory / f"{i:03}.png"), image)
    report = fit_single(left, tmp_path / "mono", DEFAULT_BOARD, "pinhole")
    assert report["training_views"] == 24 and report["fit_rms_px"] < 0.5
    intrinsic = load_intrinsic(tmp_path / "mono" / "intrinsics_pinhole.npz")
    np.testing.assert_allclose(intrinsic.K, K, atol=5)
    report = fit_pairs(left, right, tmp_path / "stereo", DEFAULT_BOARD, "pinhole")
    calibration = load_stereo(tmp_path / "stereo" / "stereo_params.npz")
    assert report["training_pairs"] == 24 and not report["rejected_views"]
    assert max(calibration.rms) < 0.5
    assert np.linalg.norm(calibration.T) == pytest.approx(60, abs=0.2)
    assert not report["physical_accuracy_verified"]
    (right / "023.png").rename(right / "unmatched.png")
    with pytest.raises(ValueError, match="same image stems"):
        fit_pairs(left, right, tmp_path / "bad", DEFAULT_BOARD, "pinhole")


def test_offline_single_camera_sets_aside_ill_conditioned_views(tmp_path, monkeypatch):
    from stereo_calibration import offline

    folder = tmp_path / "eye"
    folder.mkdir()
    pattern = DEFAULT_BOARD.create().generateImage((1400, 1000))
    objects = np.array([[0, 0, 0], [266, 0, 0], [266, 190, 0], [0, 190, 0]], dtype=float)
    source = np.array([[-0.5, -0.5], [1399.5, -0.5], [1399.5, 999.5], [-0.5, 999.5]], np.float32)
    K = np.array([[700.0, 0, 640], [0, 695.0, 360], [0, 0, 1]])
    random = np.random.default_rng(7)
    for i in range(10):
        r = random.uniform([-0.5, -0.6, -0.2], [0.5, 0.6, 0.2])
        t = random.uniform([-220, -140, 460], [80, 0, 820])
        corners = cv2.projectPoints(objects, r, t, K, np.zeros(5))[0].reshape(4, 2)
        transform = cv2.getPerspectiveTransform(source, corners.astype(np.float32))
        image = cv2.warpPerspective(pattern, transform, (1280, 720), borderValue=255)
        assert cv2.imwrite(str(folder / f"{i:03}.png"), image)
    real, calls = offline.filter_corner_outliers, []

    def flaky(views, *args, **kwargs):
        calls.append(len(views))
        if len(calls) == 1:  # As OpenCV reports a rim view it cannot condition.
            raise cv2.error("CALIB_CHECK_COND - Ill-conditioned matrix for input array 2 in "
                            "function 'CalibrateExtrinsics'")
        return real(views, *args, **kwargs)

    monkeypatch.setattr(offline, "filter_corner_outliers", flaky)
    report = fit_single(folder, tmp_path / "mono", DEFAULT_BOARD, "fisheye")
    assert report["ill_conditioned_views"] == ["002.png"] and report["training_views"] == 9
    assert calls == [10, 9] and 0 < report["qualified_deg"] <= 90
    saved = load_intrinsic(tmp_path / "mono" / "intrinsics_fisheye.npz")
    assert saved.qualified_deg == pytest.approx(report["qualified_deg"])
