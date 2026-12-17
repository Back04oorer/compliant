"""Paired 100/200 Hz evaluation on the same 1 ms plant and latency samples."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.produce_directness import bench as base
from scripts.produce_side import bench as physics
from scripts.produce_smooth.bench import ClockBench

from .control import DualRate

OUT = Path("outputs/produce_rate")
PPO = base.OUT / "selected.npz"
CONFIG = {
    "base": None,
    "fresh": (0.0, 0.0),
    "split": (0.5, 0.0),
    "lead": (0.5, 1.0),
    "partial": (0.30, 0.5),
}


class Actor(DualRate, base.Actor):
    pass


def init():
    global weights
    if (
        sha256(PPO.read_bytes()).hexdigest()
        != "5c65f52ed5ba72e2eb351509f51ef6951372eeb2eed06c500a36bfa65c96b576"
    ):
        raise ValueError("unexpected r19")
    weights = np.load(PPO)["directness"]
    with patch.object(base, "Actor", Actor):
        base.init()


def pool(n=14):
    with patch.object(base, "init", init):
        return base.pool(n)


def clocks(self, *args, **kwargs):
    kwargs["intervals"] = self.test_intervals
    kwargs["horizon"] *= 2
    return physics.Bench.run(self, *args, **kwargs)


def run(job):
    task, params, *timing = job
    legacy = base.base.b.prior.legacy
    actor = legacy.actor
    actor.settings = params
    b = legacy.r10.env.b
    # Paired, bounded jitter on the intermediate update only. Both controls
    # still sample the macro policy at the exact same 10 ms instants.
    if timing and timing[0]:
        mid = np.random.default_rng(task[0][0] + 5).integers(4, 7, 1100)
        b.test_intervals = np.column_stack((mid, 10 - mid)).ravel()
    else:
        b.test_intervals = (5,)
    original = b.run

    def sample(*args, **kwargs):
        observe = kwargs["capture"]

        def full_period(t, phase, row):
            if not actor.secondary:
                observe(t, phase, row)

        return original(*args, **dict(kwargs, capture=full_period))

    with patch.object(ClockBench, "run", clocks), patch.object(b, "run", sample):
        r = base.run((task, weights, None))
    stamp, q, _, _ = map(np.array, zip(*actor.servo_samples))
    expected = np.resize(b.test_intervals, len(stamp) - 1) * 0.001
    if not np.allclose(np.diff(stamp), expected, atol=1e-8):
        raise AssertionError("incorrect cadence")
    # Same 5 ms grid for both, including the constant halves of 100 Hz holds.
    cmd = np.array(actor.applied)[:, :7]

    def rms(x):
        return float(np.sqrt(np.mean(x * x))) if x.size else 0.0

    record = {
        k: r[k]
        for k in (
            "seed",
            "ok",
            "name",
            "fault",
            "status",
            "recontact",
            "guard",
            "speed",
            "torque",
            "margin",
            "mode",
            "tip_jerk",
            "path",
            "extra",
            "total",
            "distance",
            "rise",
            "variation",
            "work",
            "joint",
            "absent_swing",
        )
        if k in r
    }
    record.update(
        n=len(cmd),
        retries=len(r["recoveries"]),
        step=rms(np.rad2deg(np.diff(cmd, axis=0))),
        curvature=rms(np.rad2deg(np.diff(cmd, n=2, axis=0))),
        jerk5=rms(np.diff(q, n=3, axis=0) / 0.005**3)
        if len(b.test_intervals) == 1
        else None,
        latency=np.percentile(actor.latency, [50, 95, 99, 100]).tolist(),
        over=int(np.sum(np.array(actor.latency) > 5)),
    )
    return record


def compare(data):
    for key, rows in data.items():
        ref = data["base"]
        assert [r["seed"] for r in rows] == [r["seed"] for r in ref]
        good = [r for r, old in zip(rows, ref, strict=True) if r["ok"] and old["ok"]]
        print(
            key,
            "completed",
            sum(r["ok"] for r in rows),
            "/",
            len(rows),
            "contact",
            sum(r["recontact"] for r in rows),
            "hard",
            [
                (r["seed"], r["fault"])
                for r in rows
                if r["fault"] not in ("", "unsettled")
                or max(r["speed"], r["guard"], r["torque"]) >= 1
            ][:6],
            "max",
            *[round(max(r[k] for r in rows), 3) for k in ("guard", "speed", "torque")],
            "paired",
            len(good),
            *[
                round(np.mean([r[k] for r in good]), 4)
                if good and good[0][k] is not None
                else None
                for k in (
                    "step",
                    "curvature",
                    "jerk5",
                    "tip_jerk",
                    "variation",
                    "distance",
                    "total",
                )
            ],
            flush=True,
        )


def audit(group, keys):
    OUT.mkdir(parents=True, exist_ok=True)
    if group == "dev":
        tasks = base.cases(120, 220263, 201500000, 0.15)
    elif group in ("test", "jitter"):
        tasks = base.cases(600, 133061, 202500000, 0.15)
    elif group == "shift":
        tasks = base.shifted(122121, 203500000, 2)
    else:
        raise ValueError(group)
    data = {}
    with pool() as ex:
        for key in keys:
            data[key] = list(
                ex.map(
                    run,
                    ((t, CONFIG[key], group == "jitter") for t in tasks),
                    chunksize=2,
                )
            )
            (OUT / f"{group}.json").write_text(json.dumps(data, allow_nan=False))
            compare(data)


if __name__ == "__main__":
    audit(sys.argv[1], sys.argv[2:])
