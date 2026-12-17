"""Fit corrections for low-response lifts on measured input distributions."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from sim.piper_fast_grasp.produce_uplift import Uplift

from . import compare
from .paired import update
from .session import OUT

B = np.exp(-0.5 * ((np.arange(100)[:, None] - np.arange(36, 82, 6)) / 4.5) ** 2)
B /= np.maximum(1.0, B.sum(1, keepdims=True))
B *= np.clip((np.arange(100)[:, None] - 31) / 5, 0, 1)
SCALE = np.array([0.055, 0.13, 0.038, 0.094, 0.04, 0.14, 0.087, 0.37])
SAVE = OUT / "tracking"


def init():
    global a
    compare.init()
    a = Uplift(OUT / "release/swing_020.npz")
    compare.policies["tune"] = a
    a.base["tracking_context"] = np.zeros_like(a.base["context"])


def apply(theta):
    a.base["tracking_context"][[0, 3]] = B @ theta * SCALE


def pair(job):
    case, ref, noise = job
    rewards = []
    for sign in (1, -1):
        apply(ref + sign * noise)
        r = compare.run(("tune", *case))
        if r["hit"]:
            rewards.append(-55.0)
            continue
        error = min(0.28, r["dist"] if r["dist"] is not None else 0.28)
        rewards.append(
            18 * r["tray"]
            + 8 * (r["rise"] >= 0.102)
            + 20 * min(1.0, r["rise"] / 0.133)
            - 22 * r["again"]
            - 80 * error
            - 60 * r["dip"]
            - 18 * max(r["peak"] - 4.0, 0.0) ** 2
            + 2 * min(r["wrist"] / 6.0, 1.0)
        )
    return rewards


def train(pool):
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(72001)
    theta = torch.nn.Parameter(torch.zeros((2, B.shape[1], 8), dtype=torch.float64))
    opt = torch.optim.Adam([theta], lr=0.014)
    for epoch in range(81):
        ref = theta.detach().numpy().copy()
        if epoch % 20 == 0:
            apply(ref)
            np.savez(SAVE / f"swing_{epoch:03d}.npz", **a.base, tracking_theta=ref)
        if epoch == 80:
            break
        std = 0.19 - 0.105 * epoch / 80
        noise = rng.normal(0, std, (7, *ref.shape))
        jobs = []
        for j in range(len(noise)):
            for ids in ([0, 2, 5], [1]):
                i = int(rng.choice(ids))
                seed = int(rng.integers(510000, 600000)) if j > 1 else 0
                shape = int(rng.integers(6)) if seed else 0
                drag = rng.uniform(0.12, 0.22) if j != 6 else 0.0
                jobs.append(
                    ((i, seed, shape, bool(rng.integers(2)), drag), ref, noise[j])
                )
        values = np.array(list(pool.map(pair, jobs))).reshape(-1, 2, 2)
        update(theta, opt, noise, std, values, 14)
        if epoch % 10 == 0:
            print(epoch, values.mean((0, 2)), np.max(abs(ref)), flush=True)


if __name__ == "__main__":
    SAVE.mkdir(exist_ok=True)
    init()
    with ProcessPoolExecutor(
        14, mp_context=mp.get_context("fork"), initializer=init
    ) as pool:
        train(pool)
        for epoch in range(0, 81, 20):
            for name, ids in [("banana", (0, 2, 5)), ("lemon", (1,))]:
                jobs = [
                    (f"d{epoch}", *x)
                    for x in compare.cases("select") + compare.cases("replay")
                    if x[0] in ids
                ]
                rows = list(pool.map(compare.run, jobs))
                print(
                    epoch,
                    name,
                    compare.summarize(rows),
                    compare.summarize([r for r in rows if not r["seed"]])["ok"],
                    flush=True,
                )
