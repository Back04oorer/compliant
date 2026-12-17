"""Paired PPO refinement at long reaches with a measured finger-to-table reward."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np

from . import episodes as e
from .episodes import p
from .train_range import score, update


def init():
    global params
    e.init()
    params = p.load()


def trial(seed, x, y, yaw, strength, trim):
    a = e.b.a
    a.trim = trim
    min_gap = 0.10
    ids = None

    def capture(t, phase, row, actor):
        nonlocal min_gap, ids
        if actor.tip_z > 0.050:
            return
        if ids is None:
            ids = [t.m.geom(n).id for n in e.FINGERS]
        for idx in ids:
            gap = mj.mj_geomDistance(
                t.m, t.d, idx, t.m.geom("grasp_table").id, 0.04, None
            )
            min_gap = min(gap, min_gap)

    r, _ = e.run(
        seed, "normal", p.Policy(params), strength, pose=[x, y, yaw], show=capture
    )
    if r["hit"] == "collision":
        min_gap = 0.0
    value = (
        score(r)
        - 18000 * max(0.0, 0.0038 - min_gap)
        - 16 * r["recontact"]
        - 8 * (r["status"] != "swing")
    )
    return value, min_gap, r


def pair(job):
    i, seed, strength, mean, noise = job
    rng = np.random.default_rng(seed)
    x = rng.uniform(-0.56, -0.53) if rng.random() < 0.35 else -0.56
    y = float(rng.choice([-0.165, -0.165, 0.135, rng.uniform(-0.165, 0.135)]))
    yaw = rng.choice([0.0, -0.4, 0.4, rng.uniform(-0.4, 0.4)]) + rng.integers(2) * np.pi
    values = []
    for sign in (1.0, -1.0):
        trim = mean.copy()
        trim[i] += sign * noise
        values.append(trial(seed, x, y, yaw, strength, trim)[0])
    return values


def train(pool):
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(45632)
    theta = torch.nn.Parameter(torch.zeros(3, 4, 15, dtype=torch.float64))
    opt = torch.optim.Adam([theta], lr=0.038)
    scale = np.array(
        [
            0.22,
            0.40,
            0.42,
            0.45,
            0.94,
            0.36,
            0.57,
            0.57,
            0.50,
            0.57,
            0.7,
            0.7,
            0.77,
            0.57,
            0.77,
        ]
    )
    std0 = [0.0, 0.0, 0.21, 0.55, 0.8, 1.0]
    for k in range(71):
        mean = theta.detach().numpy() * scale
        if k % 10 == 0:
            np.savez(p.OUT / f"trim_{k:03d}.npz", trim=mean)
        if k == 70:
            break
        std = 0.20 - 0.12 * k / 70.0
        noise = rng.normal(0, std, (6, 3, 4, 15))
        jobs = [
            (
                i,
                3 * int(rng.integers(1730100, 1802300)) + i,
                s,
                mean,
                scale * noise[j, i],
            )
            for j, s in enumerate(std0)
            for i in range(3)
        ]
        vals = np.array(list(pool.map(pair, jobs))).reshape(6, 3, 2)
        update(theta, opt, noise, std, vals, 65.0, floor=6.0)
        if k % 10 == 0:
            print(k, vals.mean((0, 2)).round(1), mean[0, :, 4].round(2), flush=True)


def dev(job):
    k, _i, seed = job
    rng = np.random.default_rng(seed)
    x = rng.choice([-0.56, -0.56, -0.55, -0.53, -0.49])
    y = rng.choice([-0.165, -0.165, 0.135, rng.uniform(-0.165, 0.135)])
    yaw = rng.choice([-0.4, 0.0, 0.4, rng.uniform(-0.4, 0.4)]) + np.pi * rng.integers(2)
    trim = p.load(f"trim_{k:03d}.npz")["trim"]
    value, gap, r = trial(seed, x, y, yaw, rng.choice([0.0, 0.0, 0.45, 0.9, 1.0]), trim)
    return value, gap, r["good"], r["hit"] == "collision", r["arc"]


def select(pool):
    results = []
    trim = np.zeros((3, 4, 15))
    for i, n in enumerate(p.NAMES):
        jobs = [
            (k, i, 6375000 + 3 * j + i) for k in range(0, 71, 10) for j in range(60)
        ]
        vals = np.array(list(pool.map(dev, jobs, chunksize=3))).reshape(8, 60, 5)
        results.append(vals)
        m = vals.mean(1)
        score = (
            m[:, 0]
            - m[:, 3] * 320
            + np.minimum(0.002, vals[:, :, 1].min(1)) * 11500
            + 40 * m[:, 2]
        )
        k = 10 * int(np.argmax(score))
        print(n, k, m[k // 10].round(4), vals[k // 10, :, 1].min(), flush=True)
        trim[i] = p.load(f"trim_{k:03d}.npz")["trim"][i]
    np.savez(p.OUT / "trim.npz", trim=trim)
    np.savez(p.OUT / "clearance_dev.npz", results=np.stack(results))


if __name__ == "__main__":
    with ProcessPoolExecutor(
        14, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        train(pool)
        select(pool)
