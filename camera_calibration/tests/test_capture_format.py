"""Capture pixel format: explicit, enforced, never silently persisted; recordings comparable."""

import json

import cv2
import numpy as np
import pytest
from pydantic import ValidationError
from synthetic import observations

from stereo_calibration import camera as camera_module
from stereo_calibration.calibration import Calibration
from stereo_calibration.camera import CameraSource, fourcc_name
from stereo_calibration.config import CameraConfig
from stereo_calibration.controller import Controller
from stereo_calibration.format_comparison import compare_recordings
from stereo_calibration.inspection_log import InspectionLog
from stereo_calibration.rectification import horizontal_rectification
from stereo_calibration.schemas import CameraSettings
from stereo_calibration.session import Session


def known_model():
    board, views, K, D, R, T = observations(1)
    model = Calibration(views[0].image_size, K, D, K, D, R, T,
                        *horizontal_rectification(K, D, K, D, views[0].image_size, R, T), (0, 0, 0))
    return board, views[0], model


def test_config_and_schema_default_to_mjpeg_and_reject_unknown_formats():
    legacy = {"device": 2, "width": 2560, "height": 720, "fps": 30, "swap": False,
              "lens_model": "fisheye"}
    assert CameraConfig(**legacy).pixel_format == "MJPG"
    assert CameraConfig(pixel_format="YUYV").to_dict()["pixel_format"] == "YUYV"
    with pytest.raises(ValueError, match="pixel format"):
        CameraConfig(pixel_format="H264")
    assert CameraSettings(pixel_format="YUYV").pixel_format == "YUYV"
    with pytest.raises(ValidationError):
        CameraSettings(pixel_format="H264")
    assert fourcc_name(cv2.VideoWriter_fourcc(*"YUYV")) == "YUYV"


class FakeCapture:
    delivered = "MJPG"

    def __init__(self, *args):
        self.properties = {cv2.CAP_PROP_FRAME_WIDTH: 2560, cv2.CAP_PROP_FRAME_HEIGHT: 720,
                           cv2.CAP_PROP_FPS: 5.0}
        self.reads = 0

    def isOpened(self):
        return True

    def set(self, key, value):
        if key == cv2.CAP_PROP_FOURCC:
            return True  # The driver may accept the request yet deliver another format.
        self.properties[key] = value
        return True

    def get(self, key):
        if key == cv2.CAP_PROP_FOURCC:
            return float(cv2.VideoWriter_fourcc(*self.delivered))
        return self.properties[key]

    def getBackendName(self):
        return "FAKE"

    def read(self):
        self.reads += 1
        return True, np.zeros((720, 2560, 3), np.uint8)

    def release(self):
        pass


@pytest.mark.parametrize("delivered", ["MJPG", "YUYV"])
def test_camera_refuses_a_format_it_did_not_request(monkeypatch, delivered):
    monkeypatch.setattr(camera_module.cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(FakeCapture, "delivered", delivered)
    source = CameraSource(CameraConfig(pixel_format="YUYV", fps=5))
    source.start()
    try:
        if delivered == "YUYV":
            assert source.next(timeout=2) is not None
            assert source.actual["pixel_format"] == "YUYV"
        else:
            source.thread.join(timeout=2)
            assert "not the requested YUYV" in source.error
            assert source.latest is None
    finally:
        source.close()


def test_only_diagnostic_recording_may_override_a_saved_session_format(tmp_path):
    board, _, model = known_model()
    session = Session.create(tmp_path / "session", board, CameraConfig())
    session.accept_fit({"capture_ids": [], "model": model.to_dict(), "diagnostics": {}})
    session.close()
    original = (session.path / "session.json").read_bytes()
    with pytest.raises(ValueError, match="capture format is fixed"):
        Controller(session=Session(session.path), pixel_format="YUYV")
    controller = Controller(session=Session(session.path), pixel_format="YUYV",
                            inspection_log=tmp_path / "yuyv")
    try:
        assert controller.camera.pixel_format == "YUYV"
        assert controller.session.camera.pixel_format == "MJPG"
        metadata = json.loads((tmp_path / "yuyv/readings.jsonl").read_text().splitlines()[0])
        assert metadata["camera"]["pixel_format"] == "YUYV"
    finally:
        controller.close()
    assert (session.path / "session.json").read_bytes() == original


def write_recording(path, model, board, view, *, noise, fmt, candidate="c1", shift=(0, 0), frames=8):
    log = InspectionLog(path, {"candidate": candidate, "board": board.to_dict(),
                               "camera": CameraConfig(pixel_format=fmt).to_dict(),
                               "model": model.to_dict(), "source": "live"})
    rng = np.random.default_rng(3)
    jitter = {eye: rng.normal(0, noise, (len(view.left_ids), 2)) for eye in ("left", "right")}
    for i in range(frames):
        points = {}
        for eye in ("left", "right"):
            pixels = getattr(view, f"{eye}_points") + jitter[eye] + shift
            pixels = pixels + rng.normal(0, 0.01, pixels.shape)
            points[eye] = [{"id": int(k), "raw": p.tolist()} for k, p in
                           zip(getattr(view, f"{eye}_ids"), pixels)]
        log.write({"type": "frame", "frame_id": i, "inspection": {"points": points}})
    log.stream.close()


def test_comparison_reports_lower_static_noise_at_the_same_pose(tmp_path):
    board, view, model = known_model()
    write_recording(tmp_path / "mjpg", model, board, view, noise=0.4, fmt="MJPG")
    write_recording(tmp_path / "yuyv", model, board, view, noise=0.05, fmt="YUYV")
    result = compare_recordings(tmp_path / "mjpg", tmp_path / "yuyv")
    assert result["same_pose"]
    assert (result["first"]["pixel_format"], result["second"]["pixel_format"]) == ("MJPG", "YUYV")
    assert result["first"]["measured_frames"] == result["second"]["measured_frames"] == 8
    for eye in ("left", "right"):
        change = result["changes"][f"{eye}_reprojection_rms_px"]
        assert change["second"] < 0.3 * change["first"]
    assert result["first"]["temporal_rms_px"]["left"] < 0.05
    write_recording(tmp_path / "moved", model, board, view, noise=0.05, fmt="YUYV", shift=(200, 0))
    assert not compare_recordings(tmp_path / "mjpg", tmp_path / "moved")["same_pose"]
    write_recording(tmp_path / "other", model, board, view, noise=0.05, fmt="YUYV", candidate="c2")
    with pytest.raises(ValueError, match="different frozen candidates"):
        compare_recordings(tmp_path / "mjpg", tmp_path / "other")
