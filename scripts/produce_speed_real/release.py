"""Contact-sensitive PPO on the late lemon actions, all other heads frozen."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from sim.piper_fast_grasp.produce_uplift import Uplift

from . import compare
from .paired import update
from .session import OUT

B = np.exp(-0.5 * ((np.arange(100)[:, None] - np.arange(51, 86, 5)) / 3.6) ** 2)
B /= np.maximum(1.0, B.sum(1, keepdims=True))
SCALE = np.array([0.055, 0.11, 0.043, 0.12, 0.075, 0.32, 0.12, 0.55])
SAVE = OUT / "release"


def init():
    global actor, ctx
    compare.init()
    actor = Uplift(OUT / "refine/swing_060.npz")
    compare.policies["tune"] = actor
    ctx = actor.base["context"][3].copy()


def apply(theta):
    actor.base["context"][3] = ctx + (B @ theta * SCALE)


def pair(job):
    case, theta, noise = job
    scores = []
    for sign in (1, -1):
        apply(theta + noise * sign)
        r = compare.run(("tune", *case))
        score = (
            18 * r["tray"]
            + 18 * min(1.0, r["rise"] / 0.128)
            + 8 * (r["rise"] > 0.103)
            - 35 * r["again"]
            - 65 * min(0.27, r["dist"] if r["dist"] is not None else 0.27)
            - 12 * max(0, r["peak"] - 4.0) ** 2
            + 5 * min(1.0, r["wrist"] / 5.0)
        )
        scores.append(-50 if r["hit"] else score)
    return scores


def fit(pool):
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(53821)
    theta = torch.nn.Parameter(torch.zeros((B.shape[1], 8), dtype=torch.float64))
    opt = torch.optim.Adam([theta], lr=0.018)
    for epoch in range(101):
        ref = theta.detach().numpy().copy()
        if epoch % 20 == 0:
            apply(ref)
            np.savez(SAVE / f"swing_{epoch:03d}.npz", **actor.base, release_theta=ref)
        if epoch == 100:
            break
        std = 0.22 - 0.13 * epoch / 100
        noise = rng.normal(0, std, (12, *ref.shape))
        jobs = []
        for j in range(len(noise)):
            seed = int(rng.integers(99000, 112000)) if j != 0 else 0
            shape = int(rng.integers(6)) if j != 0 else 0
            drag = rng.uniform(0.08, 0.21) if j % 2 == 0 else 0.0
            jobs.append(((1, seed, shape, bool(rng.integers(2)), drag), ref, noise[j]))
        rewards = np.array(list(pool.map(pair, jobs)))
        update(theta, opt, noise, std, rewards, 20)
        if epoch % 10 == 0:
            print(epoch, rewards.mean(), np.max(abs(ref)), flush=True)


if __name__ == "__main__":
    SAVE.mkdir(exist_ok=True)
    init()
    with ProcessPoolExecutor(
        12, mp_context=mp.get_context("fork"), initializer=init
    ) as pool:
        fit(pool)
        for epoch in range(0, 101, 20):
            rows = list(
                pool.map(
                    compare.run,
                    [(f"l{epoch}", *x) for x in compare.cases("select") if x[0] == 1],
                )
            )
            print(epoch, compare.summarize(rows), flush=True)
