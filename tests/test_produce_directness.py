"""Offline tests of the capture/inference boundary and launch adapter."""

from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.produce_directness import vision
from scripts.produce_directness.policy import Directness


def test_491_is_unsent_not_an_ack():
    t = [0.1] * 8
    with pytest.raises(RuntimeError, match="491.*observe.*未发送"):
        vision.verify_reply("wait_for_pose", 491, t, "observe")
    for reply in (
        None,
        {},
        {"action_id": 490, "target": t},
        {"action_id": 491, "target": t[:-1]},
    ):
        with pytest.raises(RuntimeError, match="回执未匹配"):
            vision.verify_reply(reply, 491, t, "observe")
    vision.verify_reply({"action_id": 491, "target": t}, 491, t, "observe")


def test_frozen_inference_does_not_stop_capture(monkeypatch):
    start, release = Event(), Event()

    def infer(rgb, depth, stamp):
        start.set()
        assert release.wait(2.0)
        return (["mark"], 0)

    tr = SimpleNamespace(track=infer)
    req = SimpleNamespace(
        after=581765.0, invalid=False, frames=Mock(), candidate="old", update=Mock()
    )
    loop = SimpleNamespace(vision=SimpleNamespace(request=req))
    task = object()
    stamp = 581765.543804671
    now = stamp
    monkeypatch.setattr(vision, "monotonic", lambda: now)
    with ThreadPoolExecutor(max_workers=1) as ex:
        v = vision.Tracking(tr, ex)
        try:
            v.poll(loop, task, 1, None, stamp, None)
            assert start.wait(2.0)
            for i in range(1, 8):
                now = stamp + i / 30
                assert v.poll(loop, task, i, None, now, None) == (i, (), None)
            assert v.pending[-1] == stamp
        finally:
            release.set()
        v.pending[0].result(timeout=2)
        v.poll(loop, task, 8, None, now, None)
        assert req.candidate is None and v.delayed == 1
        req.frames.reset.assert_called_once()
        req.update.assert_not_called()
        v.pending[0].result(timeout=2)
        when = now
        now += 0.033
        image, marks, _ = v.poll(loop, task, 9, None, now, None)
        req.update.assert_called_once_with(tr, when, now)
        assert (image, marks) == (8, ["mark"])


def test_old_request_cannot_rearm(monkeypatch):
    monkeypatch.setattr(vision, "monotonic", lambda: 2.1)
    req = SimpleNamespace(after=1.0, invalid=False, update=Mock())
    loop = SimpleNamespace(vision=SimpleNamespace(request=req), observe=Mock())
    fake = Mock()
    fake.submit.return_value = Future()
    fake.submit.return_value.set_result((["old mark"], 0))
    t = vision.Tracking(Mock(), fake)
    task = object()
    t.poll(loop, task, 0, None, 2.0, None)
    loop.vision.request = SimpleNamespace(after=2.02, invalid=False, update=Mock())
    assert t.poll(loop, task, 1, None, 2.04, None) == (1, (), None)
    req.update.assert_not_called()
    loop.vision.request.update.assert_not_called()
    t.poll(loop, None, 2, None, 2.07, None)
    loop.observe.assert_not_called()


def test_missing_capture_does_not_fabricate_new_time():
    fake = Mock()
    fake.submit.return_value = Future()
    t = vision.Tracking(Mock(), fake)
    req = SimpleNamespace(after=5.0, invalid=False)
    loop = SimpleNamespace(vision=SimpleNamespace(request=req))
    t.poll(loop, object(), 0, None, 4.9, None)
    fake.submit.assert_not_called()
    assert t.pending is None


def test_tracking_raises_inference_exception():
    fake = Mock()
    fake.submit.return_value = Future()
    fake.submit.return_value.set_exception(ValueError("FP"))
    c = vision.Tracking(Mock(), fake)
    c.poll(None, None, 1, None, 0.0, None)
    with pytest.raises(ValueError, match="FP"):
        c.poll(None, None, 1, None, 0.03, None)


def test_restore_observation_at_transition_even_on_abort():
    class Base:
        def reach_commands(self, *args):
            yield self.high.copy()

    class Actor(Directness, Base):
        d = SimpleNamespace(site_xpos=np.array([[-0.35, -0.1, 0.14]]))
        tip = 0
        high = np.array([-0.35, -0.1, 0.171])
        locked = (np.array([-0.39, -0.09, 0.014]), 0.2)
        reentry = None
        obs19 = None
        retarget = False
        action19 = np.full(16, -0.5)

    a = Actor()
    saved = a.high.copy()
    g = a.reach_commands("carrot", "approach")
    assert not np.array_equal(next(g), saved)
    g.close()
    np.testing.assert_array_equal(a.high, saved)
