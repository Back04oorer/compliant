"""Pick an edge checkpoint on development seeds, independently by class and side."""

import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from sim.piper_fast_grasp.produce_range30 import OUT, initial

from . import train_range as train


def init():
    global policies
    train.init()
    policies = {i: np.load(OUT / f"edge_{i:03d}.npz")["edge"] for i in range(0, 91, 10)}


def rollout(job):
    e, side, i, j = job
    seed = 1280500 + side * 300 + i * 60 + j
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.56, -0.498) if side else rng.uniform(-0.29, -0.26)
    if j % 3 == 0:
        x = -0.56 if side else -0.26
    y = rng.uniform(-0.165, 0.135)
    yaw = rng.uniform(-0.4, 0.4)
    if j < 8:
        y = [-0.165, 0.135][j // 4]
        yaw = [-0.4, 0.4][j % 2]
    yaw += np.pi * ((j // 2) % 2)
    q, w, dt, transfer = train.starts[seed % len(train.starts)]
    a = train.b.a

    def sense(t, phase, row):
        a.effort = float(t.d.actuator_force[7])

    a.edge = policies[e]
    a.effort = 0.0
    r = train.b.run(
        train.NAMES[i],
        seed,
        1.0 if j % 4 == 3 else 0.0,
        pose=[x, y, yaw],
        initial=(q, w),
        from_hold=transfer,
        capture=sense,
        intervals=dt if j % 4 != 3 else None,
        measure=True,
    )
    return [
        train.score(r),
        bool(train.arc(r)),
        bool(train.flight(r)),
        bool(r["hit"]),
        r["lift"] >= 0.07,
        r["distance"],
    ]


def main():
    selected = initial()
    with ProcessPoolExecutor(
        14, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        res = {}
        for side in [1, 0]:
            for i, name in enumerate(train.NAMES):
                jobs = [(e, side, i, j) for e in range(0, 91, 10) for j in range(40)]
                data = np.array(list(pool.map(rollout, jobs, chunksize=4))).reshape(
                    10, 40, -1
                )
                rows = data.mean(axis=1)
                scores = (
                    rows[:, 0] + rows[:, 1] * 26 + rows[:, 2] * 32 - rows[:, 3] * 130
                )
                e = int(np.argmax(scores)) * 10
                selected[side, i] = np.load(OUT / f"edge_{e:03d}.npz")["edge"][side, i]
                res[f"{side}_{name}"] = {"epoch": e, "metrics": rows.tolist()}
                print(side, name, e, rows[e // 10].round(3), flush=True)
    np.savez(OUT / "range.npz", edge=selected)
    (OUT / "range_dev.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
