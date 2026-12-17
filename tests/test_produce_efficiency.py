"""Exercise r18 without importing hardware or loading a real camera."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.produce_efficiency.planar import MODE, TableView, banana_pose, usable
from scripts.produce_efficiency.policy import EXTRA, Efficient
from sim.piper_fast_grasp.produce_camera import CameraView


def footprint(yaw=0, bend=0.012, x=-0.39):
    u, v = np.meshgrid(np.linspace(-0.072, 0.072, 80), np.linspace(-0.017, 0.017, 34))
    uv = np.c_[u.ravel(), (v + bend * (u / 0.06) ** 2).ravel()]
    c, s = np.cos(yaw), np.sin(yaw)
    xy = uv @ np.array([[c, s], [-s, c]]) + [x, -0.09]
    return np.column_stack((xy, np.full(len(xy), 0.021)))


@pytest.mark.parametrize("yaw", np.arange(-np.pi, np.pi, 0.35))
def test_banana_reversal(yaw):
    pose = banana_pose(footprint(yaw), np.array([0.0, 0.0, 0.001]), 0.01052)
    assert pose is not None
    assert np.linalg.norm(pose[:2, 3] - [-0.39, -0.09]) < 0.007
    assert np.allclose(pose[:2, 0], [np.cos(yaw), np.sin(yaw)], atol=0.005)
    assert pose[2, 3] == pytest.approx(0.01152)


def test_reject_bad_footprint():
    pts = footprint()
    assert banana_pose(pts, None, 0.01052) is None
    for cloud in (
        pts[:200],
        footprint(bend=0),
        pts + [0, 0, 0.022],
        footprint(x=-0.548),
        pts[::2] + np.nan,
    ):
        assert banana_pose(cloud, np.zeros(3), 0.01052) is None


def test_table_label_alone_is_not_a_pose():
    pose = np.eye(4)
    view = SimpleNamespace(poses={"banana": pose})
    assert not usable(view, "banana", MODE)
    view.table_pose = pose
    assert not usable(view, "banana", "FP 2D")
    assert usable(view, "banana", MODE)
    view.poses["banana"] = pose.copy()
    assert not usable(view, "banana", MODE)


def test_no_fallback_outside_supported_fp(monkeypatch):
    view = TableView.__new__(TableView)
    view.rejections = {"banana": "FIT 20%"}
    view.poses = {}
    mask = np.ones((40, 40), bool)
    for code, name in [("FP 2D", "lemon"), ("RGB-D", "banana"), ("FP 2D", "banana")]:
        monkeypatch.setattr(
            CameraView, "locate", lambda *_, label=code: (label, (20, 20))
        )
        assert view.locate(name, None, None, mask, footprint(), False)[0] == code
        assert not view.poses


def test_no_return_on_failure_or_incomplete_release():
    class Parent:
        def motion_steps(self, name):
            yield "probe", np.zeros(7), 0.018

    class Actor(Efficient, Parent):
        z18 = np.ones(15)
        d = SimpleNamespace(qpos=np.arange(7))
        pos = np.arange(7)

    a = Actor()
    for a.status, a.age17 in [
        ("veto", 34),
        ("pause", 0),
        ("swing", 23),
        ("release", 34),
        ("no_target", 0),
    ]:
        assert len(list(a.motion_steps("banana"))) == 1
    a.status, a.age17 = "swing", 34
    rows = list(a.motion_steps("banana"))[1:]
    assert len(rows) == EXTRA and all(t == "swing" and g == 0.084 for t, q, g in rows)
