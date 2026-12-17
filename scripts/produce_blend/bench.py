"""Paired simulations. Extra measurements are never policy observations."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from scripts.produce_sweep import bench as prev

from .policy import Blend, check_base

suite = prev.suite
inputs = prev.inputs
cases = prev.old.cases


class Recorder(Blend, prev.Recorder):
    pass


def init():
    with patch.object(prev, "Recorder", Recorder):
        prev.init()
    check_base()


def pool(workers=14):
    return ProcessPoolExecutor(
        workers, mp_context=mp.get_context("spawn"), initializer=init
    )


def elapsed(phases, times, tips):
    t = np.asarray(times) - times[0]
    p = np.asarray(phases)
    xy = np.asarray(tips)
    out = {
        "entry": 0.0,
        "notch": 0.0,
        "hang": 0.0,
        "reach_s": 0.0,
        "approach_distance": 0.0,
        "overshoot": 0.0,
        "bend": 0.0,
        "variation": 0.0,
        "idle_s": 0.0,
    }
    down = np.flatnonzero(p == "descend")
    if not len(down):
        return out
    j = down[0]
    k = min(len(t), j + 24)
    if j < 3 or k <= j + 2:
        return out
    # Uniform 10 ms analysis grid, speed over a symmetric 40 ms chord.
    grid = np.arange(t[0], t[-1], 0.01)
    pos = np.column_stack([np.interp(grid, t, x) for x in xy.T])
    v = (pos[4:] - pos[:-4]) / 0.04
    sp = np.linalg.norm(v, axis=1)
    u = grid[2:-2] - t[j]
    section = (u >= -0.10) & (u < 0.13)
    if not np.any(section):
        return out
    low = sp[section].min()
    reach = sp[u < 0.21]
    if len(reach) < 3:
        return out
    peak = int(np.argmax(reach))
    ripple = (
        np.maximum(np.diff(reach[peak:]), 0).sum()
        + np.maximum(-np.diff(reach[:peak]), 0).sum()
    )
    trail = xy[:k]
    out.update(
        entry=float(low),
        notch=float(ripple),
        hang=float(0.01 * np.count_nonzero(section & (sp < 0.2))),
        reach_s=float(t[j]),
        approach_distance=float(np.linalg.norm(np.diff(trail, axis=0), axis=1).sum()),
        overshoot=float(np.maximum(np.diff(trail[:, 2]), 0).sum()),
        bend=float(np.linalg.norm(np.diff(v[u < 0.21], axis=0), axis=1).sum()),
        variation=float(np.abs(np.diff(sp)).sum()),
        idle_s=float(0.01 * np.count_nonzero(sp < 0.06)),
    )
    return out


def stroke(phases, times, tips, q):
    out = {"turn": 0.0, "lateral": 0.0, "reverse": 0.0, "wrist": 0.0, "brake": 0.0}
    p = np.asarray(phases)
    swing = np.flatnonzero(p == "swing")
    if len(swing) < 8:
        return out
    j = swing[0]
    while j and p[j - 1] == "probe":
        j -= 1
    grid = np.arange(times[j], times[-1], 0.01)
    if len(grid) < 10:
        return out
    points = np.column_stack([np.interp(grid, times, x) for x in np.asarray(tips).T])
    v = (points[4:] - points[:-4]) / 0.04
    speed = np.linalg.norm(v, axis=1)
    k = np.argmax(speed)
    diff = np.diff(points[: k + 3], axis=0)
    excess = 0.5 * (np.abs(diff).sum(0) - np.abs(diff.sum(0)))
    w = np.diff(np.asarray(q)[j:, 6])
    out.update(
        turn=float(np.linalg.norm(np.diff(v[: k + 1], axis=0), axis=1).sum()),
        lateral=float(excess[0]),
        reverse=float(excess[1]),
        wrist=float((np.abs(w).sum() - abs(w.sum())) / 2),
        brake=float(np.maximum(0, -np.diff(speed[: k + 1])).sum()),
    )
    return out


def run(args):
    job, prior, z = args
    a = prev.old.base.actor
    a.blend_action = z
    row = prev.run((job, prior))
    stamp, x, q, *_ = zip(*a.flow_samples)
    row.update(elapsed([p for p, _ in a.history], stamp, x))
    row.update(stroke([p for p, _ in a.history], stamp, x, q))
    return row


def batch(ex, jobs, base, z):
    return list(
        ex.map(
            run,
            zip(jobs, base, z if z is not None else [None] * len(jobs), strict=True),
            chunksize=2,
        )
    )


def stats(rows):
    r = prev.stats(rows)
    good = [a for a in rows if a["ok"]]
    for k in (
        "entry",
        "notch",
        "hang",
        "reach_s",
        "approach_distance",
        "overshoot",
        "bend",
        "variation",
        "idle_s",
        "pick",
        "turn",
        "lateral",
        "reverse",
        "wrist",
        "brake",
    ):
        r[k] = round(float(np.mean([a[k] for a in good])), 5) if good else None
    r["veto"] = sum(a["status"] == "veto" for a in rows)
    return r
