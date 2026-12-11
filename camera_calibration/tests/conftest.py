"""Shared test isolation."""

import pytest


@pytest.fixture(autouse=True)
def no_camera_mode_queries(monkeypatch):
    """Never query the host's real camera (/dev/video*) for its modes from a test; the
    result would depend on the machine, and the camera may belong to a running app.
    Tests that need offered modes patch ``device_modes`` themselves."""
    monkeypatch.setattr("stereo_calibration.devices.device_modes", lambda device: None)
    monkeypatch.setattr("stereo_calibration.controller.device_modes", lambda device: None)
    # The setup endpoints enumerate cameras; tests that need devices supply their own list.
    monkeypatch.setattr("stereo_calibration.web.discover_cameras", list)
