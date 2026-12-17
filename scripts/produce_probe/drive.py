"""Second PPO head selects motion intensity and duration for the closed test lift."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .train import env, episode, init, train, u


def rollout(job):
    weights, seed, mode, dr = job
    _, r = episode(weights, seed, mode, dr, False, drive_training=True)
    reward = 6.0 * r["good"] + 2.0 * r["arc"] - 4.0 * r["peak_probe"]
    if r["hit"] or r.get("estimated_peak", 1) >= 1:
        reward = -25.0
    elif r["status"] == "swing" and r["lift"] < 0.07:
        reward = -15.0
    elif r["status"] != "swing":
        reward = -5.0
    reward -= 10.0 * r["gave_up"]
    return (
        [(x, m, a, lp, reward) for x, m, a, lp, _ in env.b.a.drive.trace],
        r["good"],
        r["hit"],
        r["peak_probe"],
    )


def fit(pool):
    train.setup()
    import torch
    from torch import nn

    torch.manual_seed(10041)

    def model(n):
        return nn.Sequential(nn.Linear(9, 32), nn.Tanh(), nn.Linear(32, n))

    net, value = model(6), model(1)
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    vopt = torch.optim.Adam(value.parameters(), lr=0.009)
    base = dict(np.load(u.OUT / "ppo_030.npz"))

    def params():
        return {**base, **{"drive_" + k: v for k, v in train.weights(net).items()}}

    rng = np.random.default_rng(60814)
    for k in range(1, 51):
        weights = params()
        jobs = [
            (
                weights,
                16800000 + 48 * k + i,
                str(rng.choice(["normal"] * 6 + ["moved", "shift", "blocked"])),
                float(rng.choice([0.0, 0.35, 0.8, 1.0, 1.0])),
            )
            for i in range(48)
        ]
        rows = list(pool.map(rollout, jobs))
        batch = [row for tr, *_ in rows for row in tr]
        cols = [
            torch.as_tensor(np.asarray(col), dtype=d)
            for col, d in zip(
                zip(*batch),
                [torch.float32, torch.bool, torch.long, torch.float32, torch.float32],
            )
        ]
        train.update(net, value, opt, vopt, *cols, 0.025, epochs=4)
        if k % 5 == 0:
            print(
                k,
                sum(r[1] for r in rows),
                sum(bool(r[2]) for r in rows),
                round(np.mean([r[3] for r in rows]), 4),
                np.bincount(cols[2].numpy(), minlength=6),
                flush=True,
            )
        if k % 10 == 0:
            np.savez(u.OUT / f"drive_{k:03d}.npz", **params())


if __name__ == "__main__":
    with ProcessPoolExecutor(
        12, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        fit(pool)
