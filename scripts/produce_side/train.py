"""Antithetic PPO on the conditional joint and gripper output head."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.produce_speed_real.paired import update
from sim.piper_fast_grasp.produce_side import CENTERS, NAMES, OUT, SCALE, initial

from .bench import CENTER, HALF, Bench


def init():
    global bench
    bench = Bench()


def reward(r):
    if r["hit"]:
        return -65.0 - 10 * max(0, r["ratio"] - 1)
    if not r["release"] or not r["landed"] or r["lift"] < 0.07:
        return -22.0 + 50 * min(0.12, r["lift"])
    dist = r["distance"]
    cross = abs(r["cross"])
    vertical = abs(r["vz"])
    return (
        82 * dist
        - 38 * cross
        - 60 * max(0.0, cross - 0.25 * dist)
        - 4 * r["vy"]
        - 1.5 * abs(r["vx"])
        - 105 * max(0.0, r["height"] - 0.236)
        - 55 * max(0.0, 0.143 - r["height"])
        - 190 * r["rise"]
        - 34 * max(0.0, vertical - 0.20 * max(0.1, -r["vy"]))
        - 16 * max(0.0, vertical - 0.45)
        - 13 * r["recontact"]
        - 58 * max(0.0, r["ratio"] - 0.86) ** 2
        - 0.05 * max(0.0, max(r["accel"]) - 50)
        - 1.0 * np.mean((np.array(r["accel"]) / 55) ** 2)
    )


def pair(job):
    i, seed, strength, base, change, edge = job
    pose = None
    if edge:
        rng = np.random.default_rng(seed + 1024)
        x, y = CENTER + HALF * rng.choice([-1.0, 1.0], 2)
        pose = [x, y, rng.choice([-0.4, 0.4]) + np.pi * rng.integers(2)]
    results = []
    for sign in (1, -1):
        theta = base.copy()
        theta[i] += sign * change * SCALE
        r = bench.run(NAMES[i], seed, strength, theta, pose=pose)
        value = reward(r)
        if theta.shape[1] > len(CENTERS) and r["landed"] and not r["hit"]:
            value -= 130 * max(0.0, r["height"] - 0.275)
            value -= 20 * max(0.0, abs(r["vz"]) + 0.12 * r["vy"])
            if (
                r["vy"] < 0
                and abs(r["vz"]) < 0.24 * abs(r["vy"])
                and not r["recontact"]
                and r["rise"] < 0.019
            ):
                value += 10
        if theta.shape[1] == len(CENTERS) + 3 and "tip_z" in r:
            if i < 2:
                value -= min(26, 1700 * abs(r["tip_z"] - 0.0195))
            if r["release"] and r["release"] < 32:
                value -= 17
        results.append(value)
    return results


def fit(pool, epochs=140):
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(562475)
    prior = initial()
    theta = torch.nn.Parameter(torch.zeros_like(torch.from_numpy(prior)))
    opt = torch.optim.Adam([theta], lr=0.039)
    for step in range(epochs + 1):
        mean = theta.detach().numpy().copy()
        base = prior + mean * SCALE
        if step % 20 == 0:
            np.savez(OUT / f"step_{step:03d}.npz", theta=base)
        if step == epochs:
            break
        std = 0.32 - 0.21 * step / epochs
        noise = rng.normal(0, std, (6, *mean.shape))
        jobs = []
        for j in range(len(noise)):
            strength = (0.0, 0.28, 0.52, 0.74, 1.0, 1.0)[j] * min(1.0, 0.52 + step / 60)
            for i in range(len(NAMES)):
                jobs.append(
                    (
                        i,
                        int(rng.integers(10000, 100000)),
                        strength,
                        base,
                        noise[j, i],
                        False,
                    )
                )
        rewards = np.array(list(pool.map(pair, jobs))).reshape(-1, 3, 2)
        update(theta, opt, noise, std, rewards, 16, floor=1.0)
        if step % 5 == 0:
            print(step, rewards.mean((0, 2)).round(2), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(
        6, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        fit(pool)
