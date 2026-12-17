"""Fit a small linear output head on the locked fruit pose, using offline rollouts."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.produce_side.bench import Bench
from sim.piper_fast_grasp.produce_arc65 import NAMES, OUT, MatArc, features

from .evaluate import flight
from .train import timings

STEP = np.array([0.15, 0.1, 0.075, 0.12])


def init():
    global b, clocks
    b = Bench()
    b.a = MatArc(base())
    clocks = timings()


def base():
    return np.pad(np.load(OUT / "flow_best.npz")["theta"], ((0, 0), (0, 5), (0, 0)))


def run(job):
    w, i, j = job
    rng = np.random.default_rng(j)
    noise = np.clip(rng.normal(size=4), -1.6, 1.6)
    w = w.copy()
    w[i, 15, :4] += noise * STEP
    r = b.run(
        NAMES[i],
        j,
        0.0,
        w,
        measure=True,
        intervals=clocks[j % 5] if j % 3 == 0 else None,
    )
    return r, noise


def fit(pool):
    w = base()
    for k in range(3):
        np.savez(OUT / f"mat_{k:03d}.npz", theta=w)
        for i in range(3):
            trials = list(
                pool.map(
                    run,
                    [(w, i, j + 650000 + 1000 * k) for j in range(250)],
                    chunksize=3,
                )
            )
            rows = [(r, u) for r, u in trials if flight(r)]
            x = np.array(
                [
                    np.r_[features(np.array(r["lock"][:2]), r["lock"][2]), u]
                    for r, u in rows
                ]
            )
            target = np.array(
                [[r["cross"], r["distance"] - 0.65, r["rise"] - 0.057] for r, u in rows]
            ) / [0.12, 0.07, 0.018]
            # Regularized response to action noise. Downweight slips and large outliers.
            p = np.linalg.lstsq(x, np.clip(target, -3, 3), rcond=None)[0]
            response = p[5:]
            delta = (
                -p[:5]
                @ response.T
                @ np.linalg.inv(response @ response.T + 0.05 * np.eye(4))
            )
            w[i, 15:, :4] += 0.78 * np.clip(delta, -1.8, 1.8) * STEP
            print(
                k,
                i,
                len(rows),
                p[:3].round(2),
                response.round(2),
                w[i, 15:, :4].round(3),
                flush=True,
            )
    np.savez(OUT / "mat_003.npz", theta=w)


if __name__ == "__main__":
    with ProcessPoolExecutor(
        10, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        fit(pool)
