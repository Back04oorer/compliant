"""Paired PPO for a 65 cm arc with continuous closure and short reverse sweep."""

import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.produce_side.bench import Bench
from scripts.produce_speed_real.paired import update
from sim.piper_fast_grasp.produce_arc65 import (
    NAMES,
    OUT,
    Arc65,
    SmoothArc,
    prior,
    refinement_prior,
)
from sim.piper_fast_grasp.produce_side import SCALE

from .logs import LOG, attempts


def timings():
    clocks = []
    for rows, _ in attempts(LOG):
        stamps = np.array([r["monotonic"] for r in rows])
        ticks = np.diff(np.rint(1000 * (stamps - stamps[0])).astype(int))
        clocks.append(np.maximum(1, ticks))
    return clocks


def init(refine):
    global b, intervals
    b = Bench()
    b.a = SmoothArc(refinement_prior()) if refine else Arc65(prior())
    intervals = timings()


def reward(r, refine):
    if r["hit"] or r.get("estimated_peak", 1.0) >= 1.0:
        return -85.0
    if not r["release"] or not r["landed"] or r["lift"] < 0.07:
        return -47.0 + 70 * min(0.2, r["lift"])
    err = abs(r["distance"] - 0.65)
    z = r["vz"]
    cross = abs(r["cross"])
    if refine:
        if r["recontact"]:
            return -52.0
        return (
            76
            - 155 * err
            - 63 * cross
            - 34 * abs(z - 1.05)
            - 190 * abs(r["rise"] - 0.058)
            - 85 * max(0.0, r["backswing"] - 0.045)
            - 0.47 * r["work"]
            - 0.014 * r["jerk_rms"]
            - 5 * r["path"]
            - 14 * r["pick_s"]
            - 10 * r["motion_s"]
            - 150 * max(0.0, r["estimated_peak"] - 0.78)
        )
    return (
        64
        - 78 * err
        - 55 * cross
        - 45 * max(0.0, cross - 0.15)
        - 34 * abs(z - 1.09)
        - 125 * abs(r["rise"] - 0.061)
        - 22 * r["recontact"]
        - 11 * abs(r["vy"] + 1.94)
        - 60 * max(0.0, r["height"] - 0.27)
        - 60 * max(0.0, r["backswing"] - 0.045)
        - 0.48 * r["work"]
        - 0.013 * r["jerk_rms"]
        - 5 * r["path"]
        - 14 * r["pick_s"]
        - 10 * r["motion_s"]
        - 100 * max(0.0, r["estimated_peak"] - 0.79)
    )


def pair(job):
    i, seed, strength, base, noise, delay = job
    scores = []
    for sign in (1.0, -1.0):
        theta = base.copy()
        theta[i] += sign * noise
        clock = intervals[delay] if delay >= 0 else None
        s = b.run(NAMES[i], seed, strength, theta, intervals=clock, measure=True)
        scores.append(reward(s, isinstance(b.a, SmoothArc)))
    return scores


def train(pool, refine, epochs=100):
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(637429)
    start = refinement_prior() if refine else prior()
    scale = np.broadcast_to(SCALE, start.shape).copy() * 0.58
    scale[:, 10:] *= 0.48
    scale[:, :, 7] *= 0.6
    prefix = "flow" if refine else "arc"
    if refine:
        scale *= 0.30
        scale[:, [0, 10, 11, 12]] = 0
        scale[:, 13:] = 0.20
        rng = np.random.default_rng(231051)
    theta = torch.nn.Parameter(torch.zeros_like(torch.from_numpy(start)))
    optimizer = torch.optim.Adam([theta], lr=0.026)
    domains = [0.0, 0.18, 0.32, 0.56, 0.76, 1.0]
    if refine:
        domains = [0.0, 0.0, 0.0, 0.2, 0.5, 1.0]
    for k in range(epochs + 1):
        mean = theta.detach().numpy()
        base = start + mean * scale
        if k % 10 == 0:
            np.savez(OUT / f"{prefix}_{k:03d}.npz", theta=base)
        if k == epochs:
            break
        std = 0.22 - 0.15 * k / epochs
        noise = rng.normal(0, std, (len(domains), *mean.shape))
        jobs = [
            (
                i,
                int(rng.integers(10000, 150000)),
                strength,
                base,
                noise[j, i] * scale[i],
                int(rng.integers(5)) if j in [1, 3, 4] else -1,
            )
            for j, strength in enumerate(domains)
            for i in range(3)
        ]
        rewards = np.array(list(pool.map(pair, jobs))).reshape(-1, 3, 2)
        update(theta, optimizer, noise, std, rewards, 22.0, floor=1.0)
        if k % 5 == 0:
            print(k, rewards.mean((0, 2)).round(1), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    refine = sys.argv[1:] == ["refine"]
    with ProcessPoolExecutor(
        9, mp_context=mp.get_context("spawn"), initializer=init, initargs=(refine,)
    ) as pool:
        train(pool, refine)
