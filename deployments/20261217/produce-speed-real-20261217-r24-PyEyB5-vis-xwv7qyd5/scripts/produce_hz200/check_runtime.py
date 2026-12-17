"""Exercise the built r20 session with in-memory inputs only. Never opens a bridge."""

import json
import sys
from threading import Event
from time import monotonic

import numpy as np
from sim.piper_fast_grasp.produce_probe_check import frame, new_session

from scripts.produce_hz200.preflight import Simulated
from scripts.produce_hz200.runtime import verify_feedback
from scripts.produce_wrist.supply import handle


def trial(mode):
    loop = new_session()
    actor = loop.actor
    sim = Simulated(actor.limits)
    sim.clock = monotonic
    sim.setup({"lemon": (-0.37, -0.14, 0.0)})
    sim.name = "lemon"
    sim.z = sim.table.d.body(sim.name).xipos[2]
    sim.held_lift = sim.ratio = 0.0
    sim.origin = sim.impact = None
    sim.monitor = True
    loop.arm_run(monotonic())
    for _ in range(4):
        lock = loop.observe(
            frame(sim.table, [sim.name]),
            monotonic(),
            monotonic(),
            actor.read_checked(sim.read),
        )
    assert handle(loop, lock, monotonic(), 255)
    stamps = []
    stop = Event()

    def rpc(op, **kw):
        data = json.loads(json.dumps(kw, allow_nan=False))
        response = sim(op, **data)
        if op == "target":
            stamps.append(response["ack"])
            if len(stamps) == 2:
                if mode == "wrong_id":
                    response["action_id"] += 1
                elif mode == "wrong_target":
                    response["target"] = [0.0] * 8
                elif mode == "stale":
                    response["ack"] = stamps[0]
                elif mode == "stop":
                    stop.set()
        return json.loads(json.dumps(response, allow_nan=False))

    try:
        actor.execute(lock, sim.read, rpc, monotonic, stop, pace=mode == "paced")
    except RuntimeError as err:
        expected = {
            "wrong_id": "回执未匹配",
            "wrong_target": "回执未匹配",
            "stale": "回执时间无效",
        }
        if mode not in expected or expected[mode] not in str(err):
            raise
    else:
        if mode not in {"stop", "paced"}:
            raise AssertionError("bad response accepted")
    assert sim.events[0] == "start" and sim.events[-1] == "hold"
    if mode == "paced":
        verify_feedback(sim.targets)
        assert len(stamps) > 250 and actor.status == "swing"
        dt = np.diff(stamps)
        print(
            "in-memory only",
            len(stamps),
            "Hz",
            1 / dt.mean(),
            "interval ms p50 p95 max",
            np.percentile(dt * 1000, [50, 95, 100]),
        )
    else:
        assert len(stamps) == 2 and sim.events == ["start", "target", "target", "hold"]
        print(mode, "hold OK")


if __name__ == "__main__":
    for case in ("wrong_id", "wrong_target", "stale", "stop"):
        trial(case)
    if "--pace" in sys.argv:
        trial("paced")
