import base64
import json
from contextlib import contextmanager
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from stereo_calibration.config import DEFAULT_BOARD
from stereo_calibration.mono import CHECK, TRAIN, MonoSession, comparison
from stereo_calibration.mono_web import RGBController, create_rgb_app
from stereo_calibration.realsense import SIZE, color_profile

K = np.array([[605.0, 0, 327], [0, 605.0, 249], [0, 0, 1]])
INFO = {"K": K.tolist(), "image_size": list(SIZE), "serial": "123"}


def render(pattern, goal, index):
    board = DEFAULT_BOARD
    w, h = np.array([board.columns, board.rows]) * board.square_mm / 2
    obj = np.array([[-w, -h, 0], [w, -h, 0], [w, h, 0], [-w, h, 0]], float)
    u, v = np.array(goal.target or (0.5, 0.5)) * SIZE
    rx, ry = {
        "left": (0, -0.54),
        "right": (0, 0.54),
        "top": (0.54, 0),
        "bottom": (-0.54, 0),
        "desk": (0, 0),
    }.get(goal.kind, (0.15 * np.sin(index), 0.18 * np.cos(index)))
    z = 700.0 + 25 * np.sin(index) if goal.target or goal.kind == "desk" else 460.0
    t = np.linalg.solve(K, np.array([u, v, 1])) * z
    corners = cv2.projectPoints(obj, np.array([rx, ry, 0.0]), t, K, np.zeros(5))[0]
    src = np.array([[0, 0], [1400, 0], [1400, 1000], [0, 1000]], np.float32) - 0.5
    transform = cv2.getPerspectiveTransform(src, corners.astype(np.float32))
    high = cv2.warpPerspective(
        pattern,
        np.array([[3, 0, 1], [0, 3, 1], [0, 0, 1]]) @ transform,
        (1920, 1440),
        borderValue=255,
    )
    image = cv2.resize(high, SIZE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def test_guided_full_rgb_fit_and_fresh_checks(tmp_path):
    pattern = DEFAULT_BOARD.create().generateImage((1400, 1000))
    session = MonoSession(tmp_path, INFO)
    for i, goal in enumerate(TRAIN + CHECK):
        assert session.goal == goal
        if i in (0, len(TRAIN), len(TRAIN) + 9):
            assert not session.running
            session.set_running(True)
        frame = render(pattern, goal, i)
        if i == 0:
            original = frame.copy()
        for j in range(4 if goal.kind == "desk" else 3):
            session.process(i * 4 + j, frame, i * 2 + j * 0.4)
        assert session.goal != goal, (goal.key, session.message, session.corners)
        if i == 0:
            raw = cv2.imread(str(session.path / session.train[0]["file"]))
            np.testing.assert_array_equal(raw, original)
            assert max(p[0] for p in session.train[0]["pixels"]) > SIZE[0] / 2
        if i == len(TRAIN) - 1:
            assert not session.checks
            frozen = (session.path / "fit/intrinsics_pinhole.npz").read_bytes()
    assert session.complete and not session.running
    assert len(session.train) == 14 and len(session.checks) == 10
    assert (session.path / "fit/intrinsics_pinhole.npz").read_bytes() == frozen
    assert session.fitted.image_size == SIZE and session.fitted.lens_model == "pinhole"
    np.testing.assert_allclose(session.fitted.K, K, atol=5)
    report = json.loads((session.path / "comparison.json").read_text())
    assert report["complete"] and not report["physical_accuracy_verified"]
    assert {x["frame"] for x in session.train}.isdisjoint(x["frame"] for x in session.checks)
    assert max(report["rms_px"].values()) < 0.5


def test_failed_validation_not_hidden():
    rows = [
        {"factory": {"rms_px": 1}, "fitted": {"rms_px": None}, "corners": 12},
        {"factory": {"rms_px": 2}, "fitted": {"rms_px": 1}, "corners": 24},
    ]
    assert comparison(rows) == {"factory": pytest.approx(np.sqrt(3)), "fitted": None}


def test_rgb_lifecycle(tmp_path):
    events = []
    frame = np.full((480, 640, 3), 255, dtype=np.uint8)
    frames = iter([(1, frame), None])

    @contextmanager
    def source(serial):
        events.append(serial)

        def read():
            result = next(frames)
            if result is None:
                raise RuntimeError("disconnected")
            return result

        try:
            yield INFO, read
        finally:
            events.append("released")

    app = create_rgb_app("123", tmp_path, 8765, source)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        assert "RealSense" in client.get("/").text
        assert client.get("/assets/realsense.js").is_success
        path = "/api/rgb/"
        assert client.post(path + "open", headers={"origin": "http://other"}).status_code == 403
        assert not client.post(path + "state").json()["connected"] and not events
        assert client.post(path + "open").json()["connected"]
        state = client.post(path + "frame").json()
        image = cv2.imdecode(np.frombuffer(base64.b64decode(state["image"]), np.uint8), 1)
        assert image.shape == frame.shape and not state["corners"] and not list(tmp_path.iterdir())
        assert client.post(path + "start").json()["running"]
        assert not client.post(path + "pause").json()["running"]
        assert client.post(path + "frame").status_code == 409
        assert events == ["123", "released"]
        assert not client.post(path + "state").json()["connected"]
        client.post(path + "open")
        assert not client.post(path + "close").json()["connected"]
        assert events == ["123", "released"] * 2
        client.post(path + "open")
    assert events == ["123", "released"] * 3


def test_pen_preview_is_unannotated_and_exclusive(tmp_path):
    events = []
    frame = np.full((480, 640, 3), 100, np.uint8)

    @contextmanager
    def source(serial):
        events.append(serial)
        try:
            yield INFO, lambda: (1, frame)
        finally:
            events.append("released")

    app = create_rgb_app("123", tmp_path, 8765, source)
    owner = {"X-Pen-Preview": "my-tab"}
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:

        def post(action, headers=owner):
            return client.post("/api/rgb/" + action, headers=headers)

        assert client.get("/pen").is_success and not events
        assert post("open").json()["pen_preview"]
        assert post("start").status_code == 409
        for headers in ({}, {"X-Pen-Preview": "other-tab"}):
            for action in ("open", "frame", "close"):
                assert post(action, headers).status_code == 409
        state = post("frame").json()
        image = cv2.imdecode(np.frombuffer(base64.b64decode(state["image"]), np.uint8), 1)
        np.testing.assert_array_equal(image, frame)
        assert not list(tmp_path.iterdir()) and events == ["123"]
        assert not post("close").json()["connected"]
        assert post("open", {}).json()["connected"]
        assert post("open").status_code == 409 and post("close").status_code == 409
        assert post("close", {}).is_success
        assert post("open").is_success
    assert events == ["123", "released"] * 3

    controller = RGBController("123", tmp_path, source)
    controller.command("open", "tab")
    controller.last -= 10
    controller.release_if_idle()
    assert not controller.read and events[-1] == "released"


def test_profile_rejects_wrong_camera_mode_and_inverse_coefficients():
    rs = SimpleNamespace(
        camera_info=SimpleNamespace(name="name", serial_number="serial", firmware_version="fw"),
        stream=SimpleNamespace(color="color"),
        format=SimpleNamespace(bgr8="bgr8"),
        distortion=SimpleNamespace(none=0, brown_conrady=1, inverse_brown_conrady=2),
    )
    intr = SimpleNamespace(
        width=640, height=480, fx=605, fy=605, ppx=327, ppy=249, model=2, coeffs=[0.0] * 5
    )
    video = SimpleNamespace(fps=lambda: 30, format=lambda: "bgr8", get_intrinsics=lambda: intr)
    device = {"name": "Intel RealSense D435I", "serial": "123", "fw": "test"}
    profile = SimpleNamespace(
        get_device=lambda: SimpleNamespace(get_info=device.__getitem__),
        get_stream=lambda kind: SimpleNamespace(as_video_stream_profile=lambda: video),
    )
    assert color_profile(profile, "123", rs)["K"] == K.tolist()
    with pytest.raises(ValueError):
        color_profile(profile, "234", rs)
    intr.width = 1280
    with pytest.raises(ValueError):
        color_profile(profile, "123", rs)
    intr.width, intr.coeffs[0] = 640, 0.001
    with pytest.raises(ValueError):
        color_profile(profile, "123", rs)
