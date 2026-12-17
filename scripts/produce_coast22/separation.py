"""Repeat hard cases and evaluate a later residual handover on fresh samples."""

import json
from hashlib import sha256

import numpy as np

from . import bench as b
from .evaluate import cases, selected, validate
from .measure import OUT, dump
from .policy import BASIS, MASK, SEPARATE


def test_cases():
    return b.prepare(b.sample(600, 84537, 282600000))


def policy():
    return (selected(True), True)


def export():
    w, delayed = policy()
    np.savez(
        OUT / "r22.npz",
        w=w,
        hz=200,
        delayed=delayed,
        parent=sha256((b.s.OUT / "selected.npz").read_bytes()).hexdigest(),
        filter_mask=MASK,
        apply_mask=MASK * SEPARATE,
        basis=BASIS,
        offline_only=True,
    )


if __name__ == "__main__":
    w = policy()
    old = json.loads((OUT / "final_metrics.json").read_text())["all"]
    tasks = cases(True)
    regression = [tasks[n - 281100000] for n in old["lost"] + old["gained"]]
    dev = b.prepare(b.sample(84, 81310, 273000000))
    with b.pool(10, "holdout") as ex:
        rows = b.batch(ex, regression, w)
        dump("regression.json", rows)
        print("changed", [(r["seed"], r["ok"]) for r in rows], flush=True)
        print("delayed", b.stats(b.batch(ex, dev, w)), flush=True)
    validate(test_cases(), w, "late_", OUT / "selected.npz", workers=10)
    export()
