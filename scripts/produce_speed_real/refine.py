"""Paired PPO refinement on mixed recorded and randomized full picks."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from sim.piper_fast_grasp.produce_uplift import Uplift

from . import compare
from .paired import update
from .session import OUT
from .upswing import B

SAVE = OUT / "refine"
SCALE = np.array([0.032, 0.082, 0.022, 0.065, 0.03, 0.17, 0.036, 0.23])
INDICES = [[0, 2, 5], [3, 4], [1]]


def init():
    global base, actor
    compare.init()
    actor = Uplift(OUT / "feedback/swing_160.npz")
    actor.lemon = np.load(OUT / "lemon/raw.npz")["residual_mm"]
    compare.policies["learning"] = actor
    base = actor.base["context"].copy()


def apply(theta):
    delta = B @ theta * SCALE
    actor.base["context"][:] = base + delta[[0, 1, 1, 2]]


def reward(r):
    if r["hit"]:
        return -50.0
    if r["lift"] < 0.10:
        return -10.0 + 40 * r["lift"]
    return (
        15 * r["tray"]
        + 22 * min(1, r["rise"] / 0.145)
        + 6 * (r["rise"] >= 0.103)
        + 7 * min(r["wrist"] / 7.0, 1.0)
        + 3 * min(r["pitch"] / 35.0, 1.0)
        - 13 * r["again"]
        - 68 * min(0.30, r["dist"] if r["dist"] is not None else 0.30)
        - 78 * r["dip"]
        - 18 * max(0, r["peak"] - 4.0) ** 2
    )


def pair(job):
    case, theta, noise = job
    scores = []
    for sign in (1, -1):
        apply(theta + noise * sign)
        r = compare.run(("learning", *case))
        scores.append(reward(r))
    return scores


def fit(pool):
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(531703)
    theta = torch.nn.Parameter(torch.zeros((3, 9, 8), dtype=torch.float64))
    opt = torch.optim.Adam([theta], lr=0.009)
    for epoch in range(81):
        ref = theta.detach().numpy().copy()
        if epoch % 20 == 0:
            apply(ref)
            np.savez(
                SAVE / f"swing_{epoch:03d}.npz",
                **actor.base,
                lemon_mm=actor.lemon,
                banana_mm=actor.residual,
                refine=ref,
            )
        if epoch == 80:
            break
        std = 0.165 - 0.085 * epoch / 80
        noise = rng.normal(0, std, (6, *ref.shape))
        jobs = []
        for j in range(len(noise)):
            for ids in INDICES:
                i = int(rng.choice(ids))
                seed = 0 if j == 0 or j == 2 else int(rng.integers(34000, 70000))
                shape = 0 if not seed else int(rng.integers(6))
                drag = 0.0 if j in (1, 3) else rng.uniform(0.09, 0.215)
                jobs.append(
                    ((i, seed, shape, bool(rng.integers(2)), drag), ref, noise[j])
                )
        rewards = np.array(list(pool.map(pair, jobs))).reshape(-1, 3, 2)
        update(theta, opt, noise, std, rewards, 10, floor=0.8)
        if epoch % 10 == 0:
            print(epoch, rewards.mean((0, 2)), np.max(abs(ref)), flush=True)


if __name__ == "__main__":
    SAVE.mkdir(exist_ok=True)
    init()
    with ProcessPoolExecutor(
        14, mp_context=mp.get_context("fork"), initializer=init
    ) as pool:
        fit(pool)
