"""R6 operator session regressions. No live transport."""

from threading import Event
from time import monotonic

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("scipy")
pytest.importorskip("cv2")

from sim.piper_fast_grasp.produce_side import OUT, SPEED
from sim.piper_fast_grasp.produce_side_check import LOCK_Z, SHAPES, check
from sim.piper_fast_grasp.produce_side_limits import check_speed
from sim.piper_fast_grasp.produce_side_real import LiveSide
from sim.piper_fast_grasp.produce_speed_check import Bench

local = pytest.mark.skipif(
    not (OUT / "selected.npz").exists(), reason="requires local PPO checkpoints"
)


def test_limits_are_axis_specific():
    check_speed([0, 0, 0, 3.2, 0, 0, -3.2], "test")
    for j in range(7):
        qd = np.zeros(7)
        qd[j] = -SPEED[j]
        with pytest.raises(ValueError, match=f"J{j + 1}"):
            check_speed(qd, "test")


@local
def test_self_check_uses_training_geometry_and_sends_once_per_lock():
    from scripts.produce_side.bench import SHAPE, Z

    assert SHAPES == {k: v[0] for k, v in SHAPE.items()}
    assert LOCK_Z == Z
    groups = check()
    assert [g[0]["fruit"] for g in groups] == ["banana", "carrot", "lemon"]
    for i, rows in enumerate(groups):
        assert {r["attempt"] for r in rows} == {i + 1}
        assert [r["action_id"] for r in rows] == list(range(1, len(rows) + 1))
        assert all(
            len(r["target"]) == 8 and max(abs(np.array(r["policy_qd"])) / SPEED) < 1
            for r in rows
        )


@local
@pytest.mark.parametrize(
    ("issue", "message"),
    [
        ("speed", "实测 J2"),
        ("estimate", "估计 J3"),
        ("stale", "反馈"),
        ("position", "实测 J6"),
        ("ack", "回执"),
    ],
)
def test_bad_feedback_holds_and_cannot_replay(issue, message):
    actor = LiveSide.trained()
    sim = Bench("carrot")
    lock = sim.supply("carrot", 0)

    def read():
        state = sim.read()
        if sim.targets:
            if issue == "speed":
                state.qd[1] = 3.15
            elif issue == "estimate":
                state.qd[2] = 2.9
            elif issue == "position":
                state.q[5] = actor.limits[0, 5] - 0.01
            elif issue == "stale":
                state.joint_stamp -= 0.2
        return state

    def rpc(op, **kwargs):
        reply = sim(op, **kwargs)
        if op == "target" and issue == "ack":
            reply["action_id"] += 1
        return reply

    with pytest.raises((ValueError, RuntimeError), match=message):
        actor.execute(lock, read, rpc, monotonic, Event(), pace=False)
    assert sim.events == ["start", "target", "hold"]
    with pytest.raises(ValueError, match="已中止"):
        actor.execute(lock, read, rpc, monotonic, Event(), pace=False)
    assert sim.events == ["start", "target", "hold"]
