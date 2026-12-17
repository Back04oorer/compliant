"""In-memory replay only. No device or transport initialization."""

from threading import Event
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco")
pytest.importorskip("scipy")
pytest.importorskip("cv2")

from sim.piper_fast_grasp.produce_arc65 import OUT, LowArc
from sim.piper_fast_grasp.produce_arc65_check import check
from sim.piper_fast_grasp.produce_arc65_real import LiveArc
from sim.piper_fast_grasp.produce_once import Lock
from sim.piper_fast_grasp.produce_speed_check import Bench
from sim.piper_fast_grasp.produce_vision import Track


def test_rejects_r6_and_nonfinite_weights():
    for invalid in [np.zeros((3, 13, 8)), np.full((3, 20, 8), np.nan)]:
        with pytest.raises(ValueError, match="r7"):
            LiveArc(invalid)


local = pytest.mark.skipif(
    not (OUT / "selected.npz").exists(), reason="requires local r7 weights"
)


@local
def test_r7_operator_commands_match_offline_policy():
    actor = LowArc.trained()
    groups = check()
    assert [g[0]["fruit"] for g in groups] == ["banana", "carrot", "lemon"]
    for i, rows in enumerate(groups):
        first = rows[0]
        name = first["fruit"]
        track = Track(first["uid"], np.array(first["pose"]), monotonic(), 2)
        actor.resume = np.array(first["q_in"]) if i else None
        actor.begin(
            Lock(name, track, first["mesh_dz"]), [*first["q_in"], first["width_in"]]
        )
        for j, row in enumerate(rows, 1):
            phase, target, gap = actor.next_target(
                SimpleNamespace(
                    q=row["q_in"], qd=row["policy_qd"], width=row["width_in"]
                )
            )
            assert (phase, gap, j, i + 1) == (
                row["phase"],
                row["jaw_request"],
                row["action_id"],
                row["attempt"],
            )
            np.testing.assert_allclose(target, row["target"], atol=1e-7, rtol=1e-7)


@local
@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("speed", "实测 J1"),
        ("estimate", "估计 J1"),
        ("position", "实测 J6"),
        ("stale", "反馈"),
        ("ack", "回执"),
    ],
)
def test_rejected_step_still_holds(case, message):
    actor = LiveArc.trained()
    sim = Bench("carrot")
    lock = sim.supply("carrot", 0)

    def read():
        state = sim.read()
        if sim.targets:
            if case == "speed":
                state.qd[0] = 3.15
            if case == "estimate":
                state.qd[0] = 2.73
            if case == "position":
                state.q[5] = actor.limits[0, 5] - 0.01
            if case == "stale":
                state.joint_stamp -= 0.2
        return state

    def rpc(op, **kwargs):
        reply = sim(op, **kwargs)
        if op == "target" and case == "ack":
            reply["action_id"] += 1
        return reply

    with pytest.raises((ValueError, RuntimeError), match=message):
        actor.execute(lock, read, rpc, monotonic, Event(), pace=False)
    assert sim.events == ["start", "target", "hold"]
    with pytest.raises(ValueError, match="已中止"):
        actor.execute(lock, read, rpc, monotonic, Event(), pace=False)
    assert sim.events == ["start", "target", "hold"]
