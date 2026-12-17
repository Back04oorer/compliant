"""Physics evaluation with the same logs, clocks and limit checks as R13."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np

from scripts.produce_flow import bench as old

from .policy import Sweep, load


class Recorder(Sweep, old.Trace):
    pass


def init():
    with patch.object(old, "Trace", Recorder):
        old.init()
    old.base.actor.flow_weights = load()["flow"]


def pool(n=14):
    return ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=init)


def suite(group):
    if group == "audit":
        return old.cases(np.random.default_rng(82841), 600, 66220000)
    if group == "new":
        return old.cases(np.random.default_rng(230142), 900, 62550000)
    if group == "edge":
        return [
            old.cases(np.random.default_rng(36347), 240, 45000000)[171],
            *old.suite("regression"),
        ]
    return old.suite(group)


def inputs(jobs):
    return old.inputs(jobs, old.base.logs() + old.latest()[0])


def motion(p, t, x, w):
    t = np.array(t) - t[0]
    p = np.asarray(p)
    x = np.asarray(x)
    w = np.asarray(w)
    sp = (
        np.linalg.norm(
            [np.interp(t + 0.02, t, z) - np.interp(t - 0.02, t, z) for z in x.T], axis=0
        )
        / 0.04
    )
    out = {
        "close": 0.0,
        "idle": 0.0,
        "back": 0.0,
        "drop": 0.0,
        "fraction": 0.0,
        "path": 0.0,
        "finish": 0.0,
        "tippeak": 0.0,
        "jerk_out": 0.0,
    }
    probe = np.flatnonzero(p == "probe")
    if not len(probe):
        return out
    b = probe[-1]
    while b and p[b - 1] == "probe":
        b -= 1
    c = b
    while c and p[c - 1] == "close":
        c -= 1
    out.update(close=t[b] - t[c], idle=np.diff(t[c : b + 1])[sp[c:b] < 0.05].sum())
    sw = np.flatnonzero(p == "swing")
    if len(sw) < 5:
        return out
    j = sw[0]
    k = j + np.argmax(sp[sw])
    seg = sp[j : k + 1]
    r = np.minimum.accumulate(seg[::-1])[::-1]
    hi = np.argmax(seg - r)
    back = max(0.0, x[b : k + 1, 1].max() - x[b, 1])
    path = np.linalg.norm(np.diff(x[b : k + 1], axis=0), axis=1).sum()
    grid = np.arange(t[k], t[sw[-1]], 0.03)
    tip = np.stack([np.interp(grid, t, col) for col in x.T], axis=1)
    jerk = (
        np.sqrt(np.mean((np.diff(tip, n=3, axis=0) / 0.03**3) ** 2))
        if len(grid) > 3
        else 0.0
    )
    out.update(
        back=back,
        drop=seg[hi] - r[hi],
        fraction=(seg[hi] - r[hi]) / max(0.001, seg[hi]),
        path=path,
        finish=sp[sw[-3]],
        tippeak=sp[k],
        jerk_out=jerk,
    )
    return out


def run(arg):
    job, params = arg
    a = old.base.actor
    a.sweep_action = params
    row = old.run((job, None))
    stamp, x, _, w, _ = zip(*a.flow_samples)
    row.update(motion([p for p, _ in a.history], stamp, x, w))
    return row


def batch(ex, jobs, params):
    return list(ex.map(run, zip(jobs, params), chunksize=2))


def stats(rows):
    out = old.stats(rows)
    good = [r for r in rows if r["ok"]]
    for key in (
        "close",
        "idle",
        "back",
        "drop",
        "fraction",
        "path",
        "finish",
        "tippeak",
        "jerk_out",
        "rise",
    ):
        out[key] = round(float(np.mean([r[key] for r in good])), 5) if good else None
    out["deep"] = sum(int(r["fraction"] > 0.3) for r in good)
    out["recontact"] = sum(int(r["recontact"]) for r in rows)
    return out
