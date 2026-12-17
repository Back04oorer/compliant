"""Independent full-loop evaluation, including transfer, grip and landing."""

import json
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.banana_retry.rollout import SHAPES, Experiment
from sim.piper_fast_grasp.produce_uplift import Uplift

from . import carrot
from .session import LOG, OUT, attempts

SHAPE = {
    "banana": SHAPES,
    "carrot": carrot.SHAPES,
    "lemon": [
        (1, 0.94, 0.72),
        (1, 0.97, 0.8),
        (0.93, 0.91, 0.73),
        (0.95, 0.99, 0.84),
        (1, 1, 1),
        (0.97, 0.92, 0.76),
    ],
}


def init():
    global data, policies, envs
    data = [rows for p in [LOG, carrot.LOG] for rows, end in attempts(p)]
    policies = {}
    envs = {}


def run(job):
    step, i, seed, shape, jitter, drag = job
    if step not in policies:
        if step == "base":
            file = None
        elif step == "r5":
            file = OUT / "selected.npz"
        else:
            stage = {"l": "release", "f": "refine", "d": "tracking"}.get(
                step[0], "feedback"
            )
            epoch = int(step if stage == "feedback" else step[1:])
            file = OUT / stage / f"swing_{epoch:03d}.npz"
        policies[step] = Uplift(file)
    a = policies[step]
    name = data[i][0]["fruit"]
    if i not in envs:
        envs[i] = Experiment(rows=data[i], actor=a, shapes=SHAPE[name])
    e = envs[i]
    e.a = a
    result = e.trial(
        a.carrot if name == "carrot" else a.lemon if name == "lemon" else a.residual,
        seed=seed,
        shape=shape,
        jitter=jitter,
        drag=drag,
    )
    return dict(
        step=step,
        index=i,
        name=name,
        seed=seed,
        shape=shape,
        jitter=jitter,
        drag=drag,
        **result,
    )


def summarize(rows):
    def avg(k):
        xs = [r[k] for r in rows if r["lift"] > 0.10 and r[k] is not None]
        return round(float(np.mean(xs)), 3) if xs else None

    return dict(
        n=len(rows),
        picked=sum(int(r["lift"] > 0.10) for r in rows),
        tray=sum(int(r["tray"]) for r in rows),
        ok=sum(
            int(r["lift"] > 0.1 and r["tray"] and r["rise"] >= 0.1 and not r["again"])
            for r in rows
        ),
        recontact=sum(r["again"] for r in rows),
        faults=dict(Counter(r["hit"] for r in rows if r["hit"])),
        peak=max(r["peak"] for r in rows),
        **{k: avg(k) for k in ("rise", "vz", "wrist", "pitch", "dip", "dist")},
    )


def cases(split):
    if split == "replay":
        return [
            (i, 0, 0, j, d)
            for i in range(6)
            for j in [False, True]
            for d in (0, 0.1, 0.18, 0.22)
        ]
    n, start = {
        "select": (48, 782000),
        "test": (120, 825000),
        "holdout": (120, 912500),
        "final": (120, 982700),
    }[split]
    rng = np.random.default_rng(start)
    return [
        (
            rng.choice(index).item(),
            start + k,
            int(rng.integers(6)),
            bool(k % 2),
            float(d),
        )
        for index in ([0, 2, 5], [3, 4], [1])
        for k in range(n)
        for d in (0.0, rng.uniform(0.10, 0.22))
    ]


if __name__ == "__main__":
    import sys

    split = sys.argv[1]
    with ProcessPoolExecutor(
        14, mp_context=mp.get_context("fork"), initializer=init
    ) as pool:
        for step in sys.argv[2:]:
            rows = list(pool.map(run, [(step, *x) for x in cases(split)]))
            (OUT / f"{split}_{step}.json").write_text(json.dumps(rows, allow_nan=False))
            for name in SHAPE:
                for dr in (False, True):
                    sub = [
                        r for r in rows if r["name"] == name and bool(r["drag"]) == dr
                    ]
                    print(
                        step,
                        name,
                        "drag" if dr else "nominal",
                        summarize(sub),
                        flush=True,
                    )
