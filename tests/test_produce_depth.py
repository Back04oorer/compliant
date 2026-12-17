"""Current-frame banana surface checks, diagnostic overlays and ID continuity."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.spatial import cKDTree

pytest.importorskip("cv2")
from sim.piper_fast_grasp import produce_camera as camera
from sim.piper_fast_grasp.produce_tabletop import CENTER, PreviewModels

RADIUS = 0.01051906


def fixture_model():
    m = PreviewModels.__new__(PreviewModels)
    m.support = {"banana": RADIUS}
    m.plane = np.zeros(3)
    m.tree = {"banana": cKDTree(np.array([[0.0, 0.0, RADIUS]]))}
    m.normals = {"banana": np.array([[0.0, 0.0, 1.0]])}
    return m


def test_height_uses_entire_current_banana_cloud_in_both_directions():
    m = fixture_model()
    pose = np.eye(4)
    pose[:3, 3] = [*CENTER, RADIUS]
    cloud = np.tile([*CENTER, 2 * RADIUS], (4385, 1))
    sample = np.linspace(0, len(cloud) - 1, 900, dtype=int)
    cloud[sample[:48], 2] = 0.030
    assert np.percentile(cloud[sample, 2], 95) > 2.8 * RADIUS
    assert m.refine("banana", pose.copy(), cloud) is not None
    cloud[:, 2] = 2 * RADIUS
    cloud[np.setdiff1d(np.arange(len(cloud)), sample)[:240], 2] = 0.030
    assert np.percentile(cloud[sample, 2], 95) < 2.8 * RADIUS
    assert m.refine("banana", pose.copy(), cloud) is None
    assert m.rejection == "HEIGHT 30.0mm"
    m.plane = None
    assert m.refine("banana", pose.copy(), cloud) is None
    assert m.rejection == "TABLE"


def test_rejected_pose_has_reason_but_no_cached_xyz_or_new_id():
    m = fixture_model()
    m.K = np.array([[500.0, 0.0, 15.0], [0.0, 500.0, 15.0], [0.0, 0.0, 1.0]])
    m.base = np.eye(4)
    m.base[:3, 3] = [*CENTER, -0.65]
    T = np.eye(4)
    T[2, 3] = 0.65 + RADIUS

    def register(**kw):
        m.est["banana"].pose_last = T
        return T

    m.est = {
        "banana": SimpleNamespace(
            pose_last=None, register=register, track_one=lambda **kw: T
        )
    }
    v = camera.CameraView(m)
    cloud = np.tile([*CENTER, 2 * RADIUS], (500, 1))
    det = {"banana": (np.ones((32, 32), bool), cloud)}
    with (
        patch.object(camera, "table_plane", return_value=m.plane),
        patch.object(camera, "detections", return_value=det),
    ):
        v.track(None, None, 1.0)
        assert "banana" in v.poses
        cloud[:, 2] = 0.035
        marks, _ = v.track(None, None, 1.1)
        assert not v.poses and v.labels["banana"] == "banana-1  FP 2D"
        assert "HEIGHT 35.0mm" in marks[0][2]
        cloud[:, 2] = 2 * RADIUS
        marks, _ = v.track(None, None, 1.2)
        assert v.labels["banana"] == "banana-1  FP 3D"
        assert not v.rejections and "HEIGHT" not in marks[0][2]
        assert "banana" in v.poses
