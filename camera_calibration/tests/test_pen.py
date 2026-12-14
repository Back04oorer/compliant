import json
from contextlib import contextmanager

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.spatial.transform import Rotation
from test_realsense import INFO, K, render

from stereo_calibration.artifacts import Intrinsics
from stereo_calibration.config import DEFAULT_BOARD
from stereo_calibration.mono import CHECK, TRAIN
from stereo_calibration.mono_web import create_rgb_app
from stereo_calibration.pen import PenController, candidates, summarize_tcp
from stereo_calibration.pen_geometry import (
    CORNERS,
    camera_points,
    pivot,
    register,
    split,
)
from stereo_calibration.pen_robot import URDF, Flange

PROFILE = dict(
    INFO,
    stream="color",
    format="bgr8",
    fps=30,
    coeffs=[0.0] * 5,
    distortion="distortion.inverse_brown_conrady",
)
TIP = np.array([7.0, -23.0, 172.0])
BASE_R = Rotation.from_euler("xyz", [2.7, 0.2, -0.7]).as_matrix()
BASE_T = np.array([330.0, 120.0, 610.0])
PIVOTS = [(0, 0, 0), (0.3, 0, 0), (-0.3, 0, 0), (0, 0.3, 0), (0, -0.3, 0), (0.2, 0.15, 0.3)]
FIXED = np.array([420.0, 35.0, 15.0])


def fitted_run(root):
    run = root / "rgb-example"
    (run / "fit").mkdir(parents=True)
    (run / "source.json").write_text(
        json.dumps({"camera": PROFILE, "board": DEFAULT_BOARD.to_dict(), "lens_model": "pinhole"})
    )
    (run / "comparison.json").write_text(
        json.dumps(
            {
                "checks": [{"goal": g.key} for g in CHECK],
                "complete": True,
                "rms_px": {"fitted": 0.35},
            }
        )
    )
    Intrinsics(K, np.zeros(5), (640, 480), "pinhole").save(run / "fit/intrinsics_pinhole.npz")
    return run


def pose(i, contact, angles=(0, 0, 0)):
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_rotvec(np.asarray(angles, dtype=float)).as_matrix()
    mat[:3, 3] = contact - mat[:3, :3] @ TIP
    return {
        "T_base_flange_mm": mat.tolist(),
        "gripper_mm": 9.0,
        "first_stamp": i,
        "last_stamp": i + 0.4,
    }


def test_pivot_rank_and_residual():
    seq = [pose(i, FIXED, a) for i, a in enumerate(PIVOTS)]
    np.testing.assert_allclose(pivot(seq)["tip_flange_mm"], TIP, atol=1e-8)
    with pytest.raises(ValueError, match="姿态分布"):
        pivot([pose(i, FIXED, (0, 0, i * 0.2)) for i in range(6)])
    seq[3]["T_base_flange_mm"][1][3] += 15
    assert summarize_tcp(seq)[1]


def test_known_tilted_plane_with_distortion_and_partial_view():
    train, check = split(range(18))
    assert sorted(train + check) == list(range(18)) and not set(train) & set(check)
    D = np.array([0.12, 0.015, -0.006, -0.0075, -0.45])
    model = Intrinsics(K, D, (640, 480), "pinhole")
    r, t = np.array([0.52, -0.19, 0.20]), np.array([-110.0, -120.0, 590.0])
    xyz = CORNERS[train] @ cv2.Rodrigues(r)[0].T + t
    xy = cv2.projectPoints(CORNERS[train], r, t, K, D)[0].reshape(-1, 2)
    rays = camera_points(train, xy, model)
    np.testing.assert_allclose(rays["camera_mm"], xyz, atol=0.001)
    solution = register(rays["camera_mm"], xyz @ BASE_R.T + BASE_T)
    np.testing.assert_allclose(solution[:3, :3], BASE_R, atol=0.0001)
    np.testing.assert_allclose(solution[:3, 3], BASE_T, atol=0.001)
    with pytest.raises(ValueError):
        register(xyz, np.zeros_like(xyz))


@pytest.mark.skipif(not URDF.exists(), reason="NERO URDF is provided by the parent repository")
def test_real_urdf_and_feedback_window():
    robot = Flange()
    sample = np.zeros((15, 9))
    sample[:, 0] = np.arange(15) * 0.035
    fk = robot.measure(sample)
    np.testing.assert_allclose(np.array(fk["T_base_flange_mm"])[:3, 3], [0, 0, 749.01], atol=0.001)
    sample[-1, 2] = 0.01
    with pytest.raises(ValueError, match="移动"):
        robot.measure(sample)
    sample[-1, :] = sample[-2, :]
    with pytest.raises(ValueError, match="不连续"):
        robot.measure(sample)


def test_model_compatibility(tmp_path):
    run = fitted_run(tmp_path)
    assert not candidates(tmp_path, "456") and list(candidates(tmp_path, "123")) == [run.name]
    data = json.loads((run / "comparison.json").read_text())
    data["complete"] = False
    (run / "comparison.json").write_text(json.dumps(data))
    assert not candidates(tmp_path, "123")


class Robot:
    sha256 = "test"

    @staticmethod
    def measure(reading, tip=None):
        return reading


def demo(root, shift_after=99, *, warn=False):
    fitted_run(root)
    image = render(DEFAULT_BOARD.create().generateImage((1400, 1000)), TRAIN[0], 0)
    events = []

    @contextmanager
    def source(serial):
        events.append(serial)
        frame = np.roll(image, 6, axis=1) if len(events) > shift_after else image
        try:
            yield PROFILE, lambda: (20, frame)
        finally:
            events.append("close")

    def readings():
        yield pose(0, FIXED)
        for i, a in enumerate(PIVOTS):
            # Symmetric errors increase residuals without shifting the true tip.
            dz = (0, 3, 3, -3, -3, 0)[i] if warn else 0
            yield pose(i + 1, FIXED + [0, 0, dz], a)
        train, check = split(range(24))
        # Matches the known pose used to render the original ChArUco sheet.
        xyz = (CORNERS - [133, 95, 0]) @ Rotation.from_rotvec([0, 0.18, 0]).as_matrix().T
        xyz += np.linalg.solve(K, [320.0, 240.0, 1.0]) * 700
        for i, idx in enumerate(train + check):
            error = [0.0, 0.0, 10.0] if i == 23 else np.zeros(3)
            yield pose(i + 10, BASE_R @ xyz[idx] + BASE_T + error)

    pen = PenController("123", root, source, iter(readings()).__next__, Robot)
    return pen, source, events


def test_undo_keeps_evidence_and_bad_samples_do_not_advance(tmp_path):
    pen, _, _ = demo(tmp_path / "top_rgb")
    pen.command("start", pen.revision, "rgb-example")
    pen.command("record", pen.revision)
    pen.command("undo", pen.revision)
    assert len(pen.data["corrections"]) == 1 and not pen.data["pivot"]
    pen.command("record", pen.revision)
    token = pen.revision
    for sample, message in [
        (pose(10, FIXED, PIVOTS[1]), "太接近"),
        (pose(1, FIXED), "倒序"),
        (dict(pose(12, FIXED), gripper_mm=13), "夹爪开度"),
    ]:
        pen.reader = iter([sample]).__next__
        with pytest.raises(ValueError, match=message):
            pen.command("record", token)
        assert pen.revision == token and len(pen.data["pivot"]) == 1


def test_no_override_for_missing_or_degenerate_pivots(tmp_path):
    pen, _, _ = demo(tmp_path / "top_rgb")
    pen.command("start", pen.revision, "rgb-example")
    for n in (5, 6):
        pen.data["pivot"] = [pose(i, FIXED, (0, 0, i * 0.2)) for i in range(n)]
        assert not pen.state()["can_accept_tcp_error"]
        with pytest.raises(ValueError, match="采够|姿态分布"):
            pen.command("accept_tcp_error", pen.revision)
        assert pen.data["phase"] == "pivot"


def test_resume_preserves_original_and_checks_source_and_grip(tmp_path):
    root = tmp_path / "top_rgb"
    original, source, events = demo(root, warn=True)
    original.command("start", original.revision, "rgb-example")
    for _ in range(6):
        original.command("record", original.revision)
    file = original.path / "session.json"
    raw = file.read_bytes()
    probe = pose(9, FIXED)
    pen = PenController("123", root, source, lambda: probe, Robot)
    info = pen.state()["resume"]
    assert info["count"] == 6
    with pytest.raises(ValueError, match="原始记录"):
        pen.command("resume", pen.revision, info["run"], resume="stale")
    probe["gripper_mm"] += 2
    with pytest.raises(ValueError, match="夹爪"):
        pen.command("resume", pen.revision, info["run"], resume=info["sha256"])
    probe["gripper_mm"] -= 2
    app = create_rgb_app("123", root, 8765, source, pen=pen)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        req = {"revision": pen.revision, "run": info["run"], "resume": info["sha256"]}
        response = client.post("/api/pen/resume", json=req)
        assert response.is_success and response.json()["can_accept_tcp_error"]
        assert client.post("/api/pen/accept_tcp_error", json=req).status_code == 409
    assert not events and pen.path != original.path and pen.data["resumed_from"] == info
    assert pen.data["pivot"] == original.data["pivot"]
    pen.command("accept_tcp_error", pen.revision)
    assert file.read_bytes() == raw
    assert PenController("123", root, source, lambda: probe, Robot).state()["resume"] is None


@pytest.mark.parametrize(("moved", "warn"), [(False, False), (True, False), (False, True)])
def test_guided_pen_api(tmp_path, moved, warn):
    root = tmp_path / "top_rgb"
    pen, source, events = demo(root, shift_after=4 if moved else 99, warn=warn)
    app = create_rgb_app("123", root, 8765, source, pen=pen)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:

        def call(action):
            resp = client.post(
                "/api/pen/" + action, json={"revision": pen.revision, "run": "rgb-example"}
            )
            assert resp.is_success, resp.text
            return resp.json()

        assert "/pen" in client.get("/").text and "笔尖" in client.get("/pen").text
        s = call("state")
        assert not events and s["phase"] == "idle"
        assert call("start")["phase"] == "pivot"
        assert client.post("/api/pen/record", json={"revision": s["revision"]}).status_code == 409
        for _ in range(6):
            s = call("record")
        assert s["can_accept_tcp_error"] is warn
        wrong = "confirm" if warn else "accept_tcp_error"
        assert client.post("/api/pen/" + wrong, json={"revision": s["revision"]}).status_code == 409
        assert call("accept_tcp_error" if warn else "confirm")["phase"] == "board"
        if warn:
            saved = json.loads((pen.path / "session.json").read_text())
            warning = saved["tcp"]["accepted_warning"]
            assert warning["pose_count"] == 6 and warning["message"] == s["issue"]
            assert warning["limits"] == {"rms_mm": 2, "max_mm": 4}
        s = call("photo")
        assert len(s["train_ids"]) == 12
        assert client.get("/api/pen/image/" + s["photo"]["file"]).is_success
        for _ in range(12):
            s = call("record")
        assert s["phase"] == "review"
        assert call("confirm")["phase"] == "verify_photo"
        frozen = np.array(pen.data["T_base_camera_mm"])
        np.testing.assert_allclose(frozen[:3, 3], BASE_T, atol=6)
        assert call("photo")["phase"] == "check"
        for _ in range(12):
            s = call("record")
        assert not s["validation"] and s["phase"] == "final"
        file = pen.path / "result.json"
        assert not file.exists()
        s = call("photo")
        assert events == ["123", "close"] * 3
        if moved:
            assert s["phase"] == "invalid" and not file.exists()
            return
        assert s["phase"] == "done" and s["validation"]["max_mm"] > 8
        data = json.loads(file.read_text())
        assert data["tcp"].get("accepted_warning") == (warning if warn else None)
        assert len(data["validation"]["ids"]) == 12 and not data["applied"]
        np.testing.assert_array_equal(data["T_base_camera_mm"], frozen)
        np.testing.assert_allclose(np.array(data["T_base_camera"])[:3, 3], frozen[:3, 3] / 1000)
        np.testing.assert_allclose(
            np.array(data["T_base_camera"]) @ data["T_camera_base"], np.eye(4), atol=1e-8
        )
        assert call("reset")["phase"] == "idle" and file.exists()
