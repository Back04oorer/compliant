"""Simulated feeder. Reuse one arm, one operator loop and one initial G."""

import json
from time import monotonic

import numpy as np

from sim.piper_fast_grasp.produce_refeed_check import (
    LiveRefeed,
    PickLoop,
    RefeedBench,
    Table,
)

from .diagnose import OUT


def check(rounds=60):
    loop = PickLoop()
    actor = LiveRefeed.trained()
    sim = RefeedBench(actor.limits)
    sim.strict = False
    sim.setup({"carrot": (-0.37, -0.053, 0.0)})
    t = sim.table
    rows = []
    for i in range(rounds):
        sim.see(loop)
        choice = loop.take(i == 0, monotonic())
        if not choice:
            raise RuntimeError((i, loop.status))
        report, commands = sim.run_pick(actor, loop, choice)
        rows.append(
            {
                "index": i,
                "uid": report["uid"],
                "outcome": report["outcome"],
                "phase": commands[0]["phase"],
                "peak": sim.ratio,
                "targets": len(commands),
                "retry": actor.retry,
            }
        )
        if report["outcome"] == "miss":
            continue
        # Simulated remote feeder removes the thrown object and slides in the
        # next one. No robot coordinates are reset between attempts.
        t.d.joint(sim.name + "_free").qpos[:3] = [3.0, 2.0, -2.0]
        t.d.joint(sim.name + "_free").qvel[:] = 0.0
        if i + 1 < rounds:
            name = ("lemon", "banana", "carrot")[i % 3]
            t.placements[name] = np.array([-0.37, 0.03 if i % 2 else -0.053, 0.0])
            Table.place(t, name)
        for _ in range(30):
            t.tick(*sim.hold)
    sim.see(loop)
    if loop.auto or loop.cycles != rounds:
        raise RuntimeError((loop.cycles, loop.status))
    t.placements["banana"] = np.array([-0.37, -0.02, 0.0])
    Table.place(t, "banana")
    for _ in range(30):
        t.tick(*sim.hold)
    sim.see(loop)
    if loop.take(False, monotonic()) or not loop.take(True, monotonic()):
        raise RuntimeError("empty-zone latch")
    (OUT / "continuous.json").write_text(json.dumps(rows, indent=2))
    print(
        len(rows),
        loop.cycles,
        sim.events.count("hold"),
        max(r["peak"] for r in rows),
        flush=True,
    )


if __name__ == "__main__":
    check()
