"""Paired, clipped PPO on a Gaussian residual sampled once per grasp."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .recording import OUT
from .rollout import Experiment

SCALE = np.array([4.0, 3.0, 3.0, 26.0, 12.0, 13.0, 13.0, 13.0])


def init():
    global env
    env = Experiment(fade=False)


def run(job):
    seed, shape, param = job
    return env.trial(param, seed, shape, short=True)


def score(r):
    if r["hit"]:
        return -25.0
    return (
        6 * min(1.0, r["lift"] / 0.13)
        + 2 * min(1.0, r["both"] / 45)
        + 6 * min(1.0, r["rise"] / 0.108)
        + 9 * r["tray"]
        + 4 * (r["tray"] and r["rise"] >= 0.10)
        - 3 * r["again"]
        - 8 * max(0.0, r["peak"] - 4.0) ** 2
    )


def measures(rows):
    return {
        "n": len(rows),
        "picked": sum(int(r["lift"] > 0.10) for r in rows),
        "tray": sum(int(r["tray"]) for r in rows),
        "qualified": sum(
            int(r["tray"] and r["rise"] >= 0.10 and not r["again"]) for r in rows
        ),
        "failed": sum(bool(r["hit"]) for r in rows),
        "peak": max(r["peak"] for r in rows),
        "reward": round(np.mean([score(r) for r in rows]), 3),
    }


def fit(pool, steps, *, trial=run, scale=SCALE, out=OUT):
    import torch

    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(17326)
    theta = torch.nn.Parameter(torch.zeros(8, dtype=torch.float64))
    opt = torch.optim.Adam([theta], lr=0.056)
    best = -np.inf
    for step in range(steps + 1):
        mu = theta.detach().numpy().copy()
        if step % 10 == 0 or step == steps:
            param = scale * np.tanh(mu)
            rows = list(
                pool.map(
                    trial,
                    [(41670 + i, i % 6, param) for i in range(36)] + [(0, 0, param)],
                )
            )
            metrics = measures(rows)
            print(
                json.dumps(
                    dict(
                        step=step,
                        **metrics,
                        mm=param.round(3).tolist(),
                        anchor=rows[-1],
                    )
                ),
                flush=True,
            )
            val = (
                metrics["reward"] + 0.15 * metrics["qualified"] + score(rows[-1]) * 0.16
            )
            np.savez(out / f"epoch_{step:03d}.npz", residual_mm=param)
            if val > best:
                best = val
                np.savez(out / "raw.npz", residual_mm=param, step=step)
        if step == steps:
            break
        std = 0.62 - 0.47 * step / steps
        noise = rng.normal(0, std, (12, 8))
        params = scale * np.tanh(mu + np.vstack([noise, -noise]))
        seeds = rng.integers(1, 38000, 12)
        shapes = rng.integers(0, 6, 12)
        seeds[0] = 0
        shapes[0] = 0
        jobs = [
            (int(seeds[i % 12]), int(shapes[i % 12]), p) for i, p in enumerate(params)
        ]
        values = np.array([score(r) for r in pool.map(trial, jobs)])
        diff = np.clip(values[:12] - values[12:], -15.0, 15.0)
        adv = torch.tensor(np.r_[diff, -diff] / max(1.0, diff.std()))
        samples = torch.tensor(np.vstack([noise, -noise]))
        ref = torch.tensor(mu)
        for _ in range(4):
            delta = theta - ref
            ratio = (((samples - 0.5 * delta) * delta).sum(1) / std**2).exp()
            loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=90)
    args = parser.parse_args()
    with ProcessPoolExecutor(
        12, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        fit(pool, args.steps)
