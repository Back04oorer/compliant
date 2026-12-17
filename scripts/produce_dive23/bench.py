"""Simulated descent metrics from time-aligned physical samples, never policy inputs."""

import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.produce_coast22 import bench as b
from scripts.produce_coast22.evaluate import assess
from scripts.produce_coast22.transfer import chain
from sim.piper_fast_grasp.produce_refeed import CLOSE_Z

from . import phase, policy

OUT = Path("outputs/produce_dive23")
OUT.mkdir(exist_ok=True)
with np.load(b.OUT / "r22.npz") as parent:
    assert parent["delayed"] and parent["hz"] == 200
    COAST = parent["w"], True
BASE = b.run


def save(name, rows):
    (OUT / name).write_text(
        json.dumps(rows, default=lambda a: np.asarray(a).tolist(), allow_nan=False)
        + "\n"
    )


def measured(arg):
    r = BASE(arg)
    a = b.s.smooth.actor
    t = np.array([x[0] for x in a.actual_samples])
    phases = [k for k, _ in a.history]
    r["timing"] = None
    if "descend" in phases and "probe" in phases:
        i, j = 2 * phases.index("descend"), 2 * phases.index("probe")
        if j >= len(t) or i >= j:
            return r
        z = np.asarray(a.tip_actual)[: j + 1, 2]

        def crossing(level):
            idx = np.flatnonzero(z[i:] <= level)
            if not len(idx):
                return t[j]
            k = i + idx[0]
            if k == i:
                return t[i]
            return np.interp(level, z[[k, k - 1]], t[[k, k - 1]])

        hit = crossing(CLOSE_Z[r["name"]])
        upper = crossing(0.135)
        lower = crossing(0.055)
        # Windowed speed just above contact, for a matched braking check.
        sample = np.arange(t[i], t[j], 5)
        trace = np.interp(sample, t[: j + 1], z)
        speed = (trace[:-4] - trace[4:]) / 0.02
        low = (trace[2:-2] < 0.043) & (trace[2:-2] > 0.024)
        r["timing"] = {
            "reach": t[i] - t[0],
            "down": hit - t[i],
            "free": lower - upper,
            "close": t[j] - hit,
            "pick": t[j] - t[0],
            "near": speed[low].max(initial=0.0),
            "min_z": z[i:].min(),
            "start_z": z[i],
            "peak": speed.max(initial=0.0),
        }
    return r


def run(job):
    task, w, action, head = job
    with (
        patch.object(policy.Directness, "motion_steps", policy.wrap(w, action))
        if w is not None
        else nullcontext(),
        patch.object(b, "run", measured),
        patch.object(phase.Recovery, "pick_throw", phase.start(w, action))
        if w is not None and w.shape[1] > 6
        else nullcontext(),
    ):
        if isinstance(task, list):
            return chain((*task, head))
        return measured((task, head, None))


def batch(ex, tasks, w=None, actions=None, head=COAST):
    if actions is None:
        actions = [None] * len(tasks)
    return list(
        ex.map(
            run,
            ((t, w, z, head) for t, z in zip(tasks, actions, strict=True)),
            chunksize=1,
        )
    )


def stats(rows):
    rs = [r for r in rows if r["timing"] and r["ok"] and not r["retries"]]
    keys = ["reach", "down", "free", "close", "pick", "near", "peak", "min_z"]

    def mean(k):
        return np.mean([r["timing"][k] if k in keys else r[k] for r in rs])

    a = assess(rows)
    return [
        a["n"],
        a["ok"],
        len(a["hard"]),
        a["touch"],
        a["jaw"],
        a["retry"],
        a["retry_ok"],
    ] + [round(float(mean(k)), 4) for k in [*keys, "total", "tipjerk"]]


def dev():
    return b.prepare(b.sample(90, 1551, 312000000))
