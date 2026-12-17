"""Refine aperture feedback, grasp residuals and full-area coverage."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.produce_speed_real.paired import update
from sim.piper_fast_grasp.produce_side import NAMES, OUT, SCALE

from .train import init, pair

STAGES = {"feedback": ("round1", 1), "adaptive": ("round2", 2), "edges": ("round3", 0)}


def prior(stage):
    checkpoint, rows = STAGES[stage]
    with np.load(OUT / f"{checkpoint}.npz") as f:
        pick = np.zeros((3, rows, 8))
        return np.concatenate([f["theta"], pick], axis=1)


def fit(pool, stage):
    import torch

    torch.set_num_threads(1)
    edges = stage == "edges"
    epochs = 60 if edges else 120
    rng = np.random.default_rng(578855 + list(STAGES).index(stage))
    start = prior(stage)
    scale = np.ones_like(start)
    if stage == "adaptive":
        scale[:, :-2] = 0.42
    elif edges:
        scale[:] = 0.38
        scale[:, -3:] = 0.67
    theta = torch.nn.Parameter(torch.zeros_like(torch.from_numpy(start)))
    opt = torch.optim.Adam([theta], lr=0.023)
    for step in range(epochs + 1):
        mean = theta.detach().numpy().copy()
        base = start + mean * SCALE * scale
        if step % 15 == 0:
            np.savez(OUT / f"{stage}_{step:03d}.npz", theta=base)
        if step == epochs:
            break
        std = 0.21 - 0.14 * step / epochs
        noise = rng.normal(0, std, (8, *mean.shape))
        jobs = [
            (
                i,
                int(rng.integers(110000, 200000)),
                strength,
                base,
                noise[j, i] * scale[i],
                edges and j in (4, 7),
            )
            for j, strength in enumerate([0.0, 0.3, 0.55, 0.75, 0.9, 1.0, 1.0, 1.0])
            for i in range(len(NAMES))
        ]
        rewards = np.array(list(pool.map(pair, jobs))).reshape(-1, 3, 2)
        update(theta, opt, noise, std, rewards, 22, floor=1.0)
        if step % 5 == 0:
            print(step, rewards.mean((0, 2)).round(2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    args = parser.parse_args()
    with ProcessPoolExecutor(
        6, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        fit(pool, args.stage)
