"""Read the r18 failure and replay its observations, without ROS or devices."""

import json
import re
from hashlib import sha256
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np

BASE = Path(__file__).resolve().parents[2] / "outputs/produce_directness/r18-Q7G3Cx"
BAG = (
    BASE
    / "runs/produce_speed_real/20261217_102158_9ecefe50/20261217_102158_9ecefe50_0.mcap"
)
PIN = "f1b8f9287cc445bcfb3e0754e5fa7605e18bba47b5c95bbf21914f5b4cc3e55c"


def read():
    data = BAG.read_bytes()
    if sha256(data).hexdigest() != PIN:
        raise ValueError("unexpected trial")
    events = [json.loads(t) for t in re.findall(rb'\{"[^\x00]+?\}(?=\x00)', data)]
    rows = [r for r in events if r["event"] == "target_accepted"]
    assert [r["action_id"] for r in rows] == list(range(1, 491))
    skipped, held, end = events[-3:]
    assert skipped["event"] == "target_skipped" and skipped["action_id"] == 491
    assert held["event"] == "mit_confirmed" and end["samples"] == 490
    return rows, skipped


def replay():
    from sim.piper_fast_grasp.produce_once import Lock
    from sim.piper_fast_grasp.produce_probe_session import ProbeSession
    from sim.piper_fast_grasp.produce_vision import Track

    rows, skipped = read()
    loop = ProbeSession()
    a = loop.actor

    def lock(r):
        return Lock(
            r["fruit"],
            Track(r["uid"], np.array(r["pose"]), monotonic(), 3),
            r["mesh_dz"],
        )

    loop.arm_run(monotonic())
    first = lock(rows[0])
    assert loop.start(first, monotonic())
    a.current = first
    a.previous_stamp = -np.inf
    a.begin(first, [*rows[0]["q_in"], rows[0]["width_in"]])
    tip = []
    error = []
    for r in rows:
        if r["decision"] == "pick" and r["r17_decisions"]:
            loop.vision.request.candidate = lock(r)
        a.sample_stamp = r["joint_sample"]
        a.effort = r["grip_effort"]
        cmd = a.next_target(
            SimpleNamespace(q=r["q_in"], qd=r["policy_qd"], width=r["width_in"])
        )
        tip.append(a.d.site_xpos[a.tip].copy())
        assert cmd[0] == r["phase"], r["action_id"]
        assert a.decisions_this_tick() == r["r17_decisions"]
        error.append(np.abs(np.array(cmd[1]) - r["target"]))
    print("max error", np.max(error, axis=0))
    ages = [r["monotonic"] - r["image_time"] for r in rows]
    print(
        "confirmed",
        len(rows),
        "last",
        1000 * ages[-1],
        "skipped",
        1000 * (skipped["monotonic"] - skipped["image_time"]),
    )
    t = np.array(tip)
    for lo, hi in ((0, 66), (66, 190), (190, 284), (284, 359), (359, 409), (409, 489)):
        print(
            lo + 1,
            hi + 1,
            np.linalg.norm(np.diff(t[lo : hi + 1], axis=0), axis=1).sum(),
            np.linalg.norm(t[hi] - t[lo]),
        )


if __name__ == "__main__":
    replay()
