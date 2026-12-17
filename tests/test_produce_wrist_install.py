"""R11 admission and weight validation, without ROS or hardware."""

from pathlib import Path

import numpy as np
import pytest

from scripts.produce_wrist import bounds
from scripts.produce_wrist.startup import initial_feedback

CENTER = np.array([-0.41, -0.015])
HALF = np.array([0.15, 0.15])


def test_initial_snapshot_must_receive_fresh_feedback():
    from unittest.mock import Mock

    read = Mock(side_effect=TimeoutError("timed out"))
    with pytest.raises(TimeoutError, match="can0 连续 3 次.*未进入 M"):
        initial_feedback(read, "can0")
    assert read.call_count == 3
    sample = object()
    read = Mock(side_effect=[TimeoutError(), sample])
    assert initial_feedback(read, "can0") is sample
    assert read.call_count == 2
    read = Mock(side_effect=ValueError("异常反馈"))
    with pytest.raises(ValueError, match="异常反馈"):
        initial_feedback(read, "can0")
    assert read.call_count == 1


def test_wrist_workspace_and_camera_polygon():
    def admit(x, y, angle):
        return bounds.inside(np.array([x, y]), angle, CENTER, HALF)

    for yaw in np.linspace(-np.pi, np.pi, 25):
        assert admit(-0.41, -0.165, yaw)
        assert admit(-0.41, 0.135, yaw)
        assert admit(-0.55, 0.0, yaw)
        assert not admit(-0.56, -0.165, yaw)
        assert not admit(-0.56, -0.14, yaw)
        assert not admit(-0.26, 0.136, yaw)
    assert not admit(-0.4, 0, np.nan)
    base = np.eye(4)
    base[2, 3] = -0.998
    px = bounds.area(np.diag([100000.0, 100000.0, 1.0]), base, CENTER, HALF) / 100000
    assert np.max(np.linalg.norm(px, axis=1)) <= 0.55001
    np.testing.assert_allclose(px.max(0), CENTER + HALF)
    assert np.isclose(px[:, 1].min(), -0.165)
    assert np.all(abs(px - CENTER) <= HALF + 0.00001)


def test_reject_truncated_pixels():
    mask = np.zeros((480, 640), bool)
    mask[180:300, 90:110] = True
    assert not bounds.clipped(mask)
    for edge in ((0, 10), (10, 0), (-1, 210), (35, -2)):
        mask[edge] = True
        assert bounds.clipped(mask)
        mask[edge] = False


@pytest.mark.skipif(
    not Path("outputs/produce_wrist/margin.npz").is_file(), reason="r11 weights"
)
def test_no_fallback_on_invalid_weights(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    pytest.importorskip("cv2")
    from scripts.produce_wrist import runtime

    assert runtime.load_network().w["margin"].shape == (26, 6)
    monkeypatch.setattr(runtime, "OUT", tmp_path)
    (tmp_path / "margin.npz").write_bytes(b"x")
    with pytest.raises(ValueError, match="校验失败"):
        runtime.load_network()
