"""Check the old-frequency simulated clock and localize candidate rejections."""

import numpy as np

from sim.piper_fast_grasp.student_trial import jaw_gap_limit

from . import bench
from .audit import weights
from .compare import read
from .link import Link, bank
from .records import logs, write


def clock_stats(streams):
    intervals, age, bridge, repeat = [], [], [], []
    for stamp, q_age, bridge_age in streams:
        intervals.extend(np.diff(stamp))
        age.extend(q_age)
        bridge.extend(bridge_age)
        repeat.extend(np.diff(stamp - q_age) == 0)
    return {
        "n": len(age),
        "hz": 1000 / np.mean(intervals),
        "duplicate_fraction": np.mean(repeat),
        "interval_ms": np.percentile(intervals, [50, 95]),
        "age_ms": np.percentile(age, [50, 95]),
        "bridge_age_ms": np.percentile(bridge, [50, 95]),
    }


def simulated():
    db = bank()
    for row in read("fresh", "100"):
        if row["profile"] != "legacy":
            continue
        link = Link(db, row["seed"], "mix")
        idx = slice(0, row["n"], 2)
        yield np.r_[0, link.dt.cumsum()][idx], link.age[idx], link.bridge_age[idx]


def rejections():
    bench.init()
    net = weights("selected")
    actor = bench.base.base.b.prior.legacy.actor
    result = []
    for group, args in (
        ("fresh", (480, 114679, 231000000, 0.15)),
        ("normal", (600, 21351, 214500000, 0.15)),
        ("blind", (360, 733613, 225500000, 0.15)),
    ):
        tasks = bench.base.cases(*args)
        for task, original in zip(tasks, read(group, "selected"), strict=True):
            if not original["bridge_rejects"]:
                continue
            row = bench.run((task, net, "mix"))
            link = actor.plant
            n = row["n"]
            stamps = np.array([s[0] for s in actor.actual_samples])
            fingers = link.traj[stamps - link.bridge_age[:n], 7:]
            width = fingers[:, 0] - fingers[:, 1]
            cmd = np.asarray(actor.applied)[:, 7]
            limit = np.array(
                [
                    jaw_gap_limit(u, w, fast_close=True)
                    for u, w in zip(cmd, width, strict=True)
                ]
            )
            excess = abs(cmd - width) - limit
            j = int(excess.argmax())
            np.testing.assert_allclose(excess[j] * 1000, original["bridge_excess_mm"])
            result.append(
                {
                    "group": group,
                    "seed": row["seed"],
                    "name": row["name"],
                    "phase": actor.history[j // 2][0],
                    "tick": j,
                    "measured_mm": width[j] * 1000,
                    "target_mm": cmd[j] * 1000,
                    "allowed_mm": limit[j] * 1000,
                    "excess_mm": excess[j] * 1000,
                }
            )
    return result


if __name__ == "__main__":
    stats = {
        "real_fit": clock_stats(
            (a.ack, a.ack - a.sensor, a.ack - a.bridge) for a in logs() if a.fit
        ),
        "real_test": clock_stats(
            (a.ack, a.ack - a.sensor, a.ack - a.bridge) for a in logs() if not a.fit
        ),
        "sim_100_legacy": clock_stats(simulated()),
        "rejects": rejections(),
    }
    write("diagnostics", stats)
    print(stats)
