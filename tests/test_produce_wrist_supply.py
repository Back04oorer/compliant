"""RUN semantics with synthetic, timestamped camera inputs. Never opens devices."""

from types import SimpleNamespace as N

import numpy as np
import pytest

from scripts.produce_wrist.supply import Supply, feedback_error, handle

pytest.importorskip("mujoco")
pytest.importorskip("cv2")
from sim.piper_fast_grasp.produce_probe_session import ProbeSession

if issubclass(ProbeSession, Supply):
    Loop = ProbeSession
else:

    class Loop(Supply, ProbeSession):
        @staticmethod
        def describe(view, frames):
            return "waiting"


@pytest.fixture
def loop():
    # The Legion package installs the mixin on ProbeSession itself.
    t = Loop()
    t.arm_run(1.0)
    return t


def frame(loop, now, *, empty=False, bad="", speed=0, serial=1, angle=0, delay=0):
    pose = np.eye(4)
    pose[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    pose[:3, 3] = [-0.41, 0.03, 0.02]
    view = N(
        models=N(support={"banana": 0.0}),
        labels={} if empty else {"banana": bad or "FP 3D"},
        poses={"banana": pose},
        count={"banana": serial},
    )
    return loop.observe(view, now, now + delay, N(joint_stamp=now, qd=[speed] * 7))


def ready(loop, t):
    for i in range(3):
        assert frame(loop, t + 0.04 * i) is None
    lock = frame(loop, t + 0.12)
    assert lock
    return lock


def finish(loop, lock, stamp, status):
    loop.actor.status = status
    loop.actor.current = lock
    loop.completed(stamp)


def test_run_empty_refill_same_id(loop):
    for t in (5, 20, 45):
        for i in range(3):
            assert frame(loop, t + 0.04 * i, empty=True) is None
        assert loop.auto and not loop.busy
        lock = ready(loop, t + 1)
        assert handle(loop, lock, t + 1.13, 255)
        assert not handle(loop, lock, t + 1.14, 255)
        finish(loop, lock, t + 3, "swing")
        assert loop.auto and not loop.busy and loop.frames.latest is None
        assert frame(loop, t + 3) is None
    assert loop.cycles == 3


def test_discard_unstable_outdated_and_changed_id(loop):
    assert frame(loop, 2) is None
    assert frame(loop, 2.04) is None
    assert frame(loop, 2.08, angle=0.2) is None
    assert frame(loop, 2.12, angle=0.2) is None
    assert frame(loop, 2.16, angle=0.2, serial=2) is None
    for i, bad in enumerate(["FP 3D EDGE", "FP 2D", "FP 3D EDGE"]):
        assert frame(loop, 2.2 + i * 0.04, bad=bad) is None
    assert frame(loop, 2.31, delay=0.21) is None
    assert frame(loop, 2.6, speed=0.3) is None
    assert ready(loop, 5.0)
    assert frame(loop, 5.12) is None
    assert loop.frames.latest is None


@pytest.mark.parametrize("busy", [False, True])
def test_pause_latches_even_when_target_returns(loop, busy):
    lock = ready(loop, 2)
    if busy:
        assert handle(loop, lock, 2.13, 255)
    assert not handle(loop, lock, 2.14, ord("P"))
    if busy:
        finish(loop, lock, 4, "no_target")
    assert not loop.auto
    for i in range(9):
        assert frame(loop, 5 + i * 0.04, empty=i < 3) is None
    assert not handle(loop, lock, 5.4, ord("G"))
    with pytest.raises(RuntimeError):
        loop.arm_run(6)


def test_no_target_needs_empty_and_new_lock(loop):
    lock = ready(loop, 2)
    assert handle(loop, lock, 2.13, 255)
    finish(loop, lock, 4, "no_target")
    for i in range(6):
        assert frame(loop, 5 + 0.04 * i) is None
    assert frame(loop, 5.3, empty=True) is None
    assert handle(loop, ready(loop, 6), 6.13, 255)


def test_fault_does_not_rearm(loop):
    lock = ready(loop, 2)
    assert handle(loop, lock, 2.13, 255)
    finish(loop, lock, 4, "veto")
    assert frame(loop, 5, empty=True) is None
    assert not loop.auto
    state = N(ready=False, stamp=5, joint_stamp=5.01, mode_detail="test")
    assert "60.0ms" in feedback_error(state, 5.07)
    assert "ready=False" in feedback_error(state, 5.07)
