"""Read-only visual continuity and fresh lock boundaries."""

from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("cv2")
from scripts.produce_directness import vision
from scripts.produce_efficiency.planar import TableView, usable
from sim.piper_fast_grasp import produce_camera as camera
from sim.piper_fast_grasp.produce_occlusion import Footprint, Foreground, cut_edge


def frame():
    rgb = np.full((80, 120, 3), [255, 220, 0], dtype=np.uint8)
    depth = np.full((80, 120), 0.7, dtype=np.float32)
    mask = np.zeros(depth.shape, bool)
    mask[20:60, 30:90] = True
    return rgb, depth, mask


def test_unregistered_yellow_fragment_has_no_class_id_or_control(monkeypatch):
    rgb, depth, mask = frame()
    assert not cut_edge(depth, *np.nonzero(mask))
    depth[:, :30] -= 0.09
    assert cut_edge(depth, *np.nonzero(mask))
    model = SimpleNamespace(K=np.eye(3), base=np.eye(4))
    view = TableView(model)

    def segment(*args, fragments, **kw):
        fragments.append(((30, 20, 60, 40), False))
        return {}

    monkeypatch.setattr(camera, "detections", segment)
    marks, _ = view.track(rgb, depth, 1.0)
    assert marks[0][2] == "banana/lemon?  PARTIAL" and marks[0][1] is None
    assert not any(view.count.values()) and not view.poses and not view.labels


def test_reference_expires_after_full_cover(monkeypatch):
    rgb, depth, mask = frame()
    view = TableView(SimpleNamespace(K=np.eye(3), base=np.eye(4)))
    view.last["banana"] = np.zeros(3)
    view.count["banana"] = 1
    view.foreground.refs["banana"] = Footprint.capture(mask, depth, 1.0)
    monkeypatch.setattr(camera, "detections", lambda *a, **kw: {})
    assert view.track(rgb, depth - 0.1, 1.05)[0]
    assert not view.track(rgb, depth - 0.1, 1.75)[0]
    assert not view.foreground.refs and not view.poses


def test_partial_keeps_identity_not_pose_or_table_fallback(monkeypatch):
    rgb, depth, mask = frame()
    cloud = np.tile([-0.4, -0.02, 0.02], (mask.sum(), 1))
    model = SimpleNamespace(K=np.eye(3), base=np.eye(4))
    view = TableView(model)

    def locate(name, *args):
        view.poses[name] = np.eye(4)
        return "FP 3D", (60, 40)

    spy = Mock(side_effect=locate)
    monkeypatch.setattr(view, "locate", spy)
    det = {"banana": (mask, cloud)}
    monkeypatch.setattr(camera, "detections", lambda *a, **kw: det)
    view.track(rgb, depth, 1.0)
    assert view.count["banana"] == 1
    blocked = depth.copy()
    blocked[:, :60] -= 0.09
    det = {"lemon": (mask & (np.arange(120) >= 60), cloud)}
    for stamp in np.arange(1.05, 2.2, 0.05):
        marks, _ = view.track(rgb, blocked, stamp)
        assert not view.poses and view.table_pose is None
        assert view.labels == {"banana": "banana-1  PARTIAL 50%"}
        assert not usable(view, "banana", view.labels["banana"])
        assert marks[0][:2] == ((60, 20, 30, 40), None)
        view.draw(rgb, marks, "")
    det = {}
    view.track(rgb, depth - 0.09, 2.25)
    assert view.labels == {"banana": "banana-1  OCCLUDED"}
    assert not view.poses and spy.call_count == 1
    det = {"banana": (mask, cloud)}
    view.track(rgb, depth, 2.3)
    assert view.count["banana"] == 1 and spy.call_count == 2
    det = {}
    view.track(rgb, depth + 0.06, 2.4)
    assert not view.labels and not view.foreground.refs
    det = {"banana": (mask, cloud)}
    view.track(rgb, depth, 3.2)
    assert view.count["banana"] == 2


def test_missing_depth_is_not_measured_or_empty_when_part_still_visible():
    rgb, depth, mask = frame()
    fp = Footprint.capture(mask, depth, 1.0)
    depth[:, :60] = 0
    assert fp.observe("banana", rgb, depth) == ((60, 20, 30, 40), 0.5)
    assert fp.observe("banana", rgb * 0, depth) is None


def test_disjoint_fruit_and_empty_table_are_not_held():
    rgb, depth, mask = frame()
    front = Foreground()
    front.refs["banana"] = Footprint.capture(mask, depth, 1.0)
    det = {"banana": (~mask, None)}
    assert not front.filter(det, rgb, depth - 0.1, 1.05)
    assert "banana" in det and not front.refs


def test_stroke_uses_live_pixels_with_no_gpu_or_control_call():
    rgb, depth, mask = frame()
    view = SimpleNamespace(foreground=Foreground(), count={"banana": 1})
    view.foreground.refs["banana"] = Footprint.capture(mask, depth, 1.0)
    depth[:, :60] -= 0.09
    loop = SimpleNamespace(vision=SimpleNamespace(request=None))
    tracker = vision.Tracking(view, Mock())
    _, marks, lock = tracker.poll(loop, object(), rgb, depth, 1.2, None)
    assert marks[0][2] == "banana-1  PARTIAL 50%" and lock is None
    assert tracker.poll(loop, object(), rgb, depth, 4.5, None)[1] == ()
    tracker.worker.submit.assert_not_called()


def test_pending_outline_never_reuses_pose_or_refreshes_timestamp(monkeypatch):
    worker = Mock()
    f = Future()
    f.set_result(((((10, 10, 20, 20), (20, 20), "banana-1  FP 3D", (0, 255, 0)),), 1))
    worker.submit.side_effect = [f, Future()]
    tr = vision.Tracking(Mock(), worker)
    loop = Mock()
    loop.observe.return_value = None
    now = 1.0
    monkeypatch.setattr(vision, "monotonic", lambda: now)
    tr.poll(loop, None, 1, None, 1.0, None)
    now = 1.04
    tr.poll(loop, None, 2, None, now, None)
    now = 1.07
    im, marks, lock = tr.poll(loop, None, 3, None, now, None)
    assert im == 3 and marks[0][1:3] == (None, "banana-1  ...") and lock is None
    now = 1.12
    assert tr.poll(loop, None, 4, None, now, None) == (4, (), None)
    loop.observe.assert_called_once()
