"""Matched-rollout PPO on both margins, using the incumbent grip checks for scoring."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.produce_speed_real.paired import update
from sim.piper_fast_grasp.produce_range30 import OUT, Edge, initial

from .survey import NAMES, Bench, Refeed, arc, flight, snapshots


class Reference(Edge, Refeed):
    def begin(self, selection, seed):
        super().begin(selection, seed)
        self.close_z += self.extra_z


def init():
    global b, starts
    b = Bench()
    b.a = Reference.trained()
    starts = snapshots()


def score(r):
    if r["hit"] or r.get("estimated_peak", 1.0) >= 1:
        return -80.0
    if r["lift"] < 0.07 or not r["landed"]:
        return -30.0 + 100 * min(0.07, r["lift"])
    return (
        45.0
        + 12 * flight(r)
        + 5 * arc(r)
        - 26 * r["recontact"]
        - 86 * abs(r["distance"] - 0.655)
        - 90 * abs(r["rise"] - 0.060)
        - 36 * abs(r["cross"])
        - 7 * abs(r["vz"] - 1.06)
        - 4 * r["pick_s"]
        - 0.20 * r["work"]
        - 0.006 * r["jerk_rms"]
        - 115 * max(0.0, 0.02 - min(r["clearance"]))
    )


def pair(args):
    seed, side, i, dr, params, noise = args
    rng = np.random.default_rng(seed)
    n = NAMES[i]
    x = rng.uniform(-0.565, -0.507) if side else rng.uniform(-0.285, -0.238)
    if rng.random() < 0.3:
        x = -0.56 if side else -0.26
    y = rng.uniform(-0.165, 0.135)
    yaw = rng.uniform(-0.40, 0.40) + np.pi * rng.integers(2)
    q, w, dt, transfer = starts[seed % len(starts)]
    a = b.a

    def sense(t, phase, row):
        a.effort = float(t.d.actuator_force[7])

    scores = []
    for sign in [1.0, -1.0]:
        a.edge = params.copy()
        a.edge[side, i] += noise * sign
        a.effort = 0.0
        r = b.run(
            n,
            seed,
            dr,
            pose=[x, y, yaw],
            initial=(q, w),
            from_hold=transfer,
            capture=sense,
            intervals=dt if dr < 0.4 else None,
            measure=True,
        )
        scores.append(score(r))
    return scores


def train(pool, epochs):
    import torch

    torch.set_num_threads(1)
    base = initial()
    theta = torch.nn.Parameter(torch.zeros((6, *base.shape[2:]), dtype=torch.float64))
    opt = torch.optim.Adam([theta], lr=0.036)
    rng = np.random.default_rng(81540)
    domains = [0.0, 0.0, 0.25, 0.76]
    for k in range(epochs + 1):
        params = base + theta.detach().numpy().reshape(base.shape)
        if k % 10 == 0:
            np.savez(OUT / f"edge_{k:03d}.npz", edge=params)
        if k == epochs:
            break
        std = 0.20 - 0.12 * k / epochs
        noise = rng.normal(0, std, (len(domains), *theta.shape))
        jobs = [
            (int(rng.integers(750000, 940000)), s // 3, s % 3, d, params, noise[j, s])
            for j, d in enumerate(domains)
            for s in range(6)
        ]
        rew = np.array(list(pool.map(pair, jobs))).reshape(len(domains), 6, 2)
        update(theta, opt, noise, std, rew, 37.0, floor=3.0)
        if k % 5 == 0:
            print(k, rew.mean((0, 2)).round(2), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(
        15, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        train(pool, 90)
