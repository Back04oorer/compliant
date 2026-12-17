"""Offline tests near the reach boundary using the same r11 actions as deployment."""

from collections import Counter
from functools import partial
from itertools import product

import numpy as np

from .policy import NAMES, OUT, Network, features
from .rollout import pool, run


def main(boundary=False):
    model = Network(OUT / "margin.npz")
    jobs = []
    for j, (x, y, yaw) in enumerate(
        product(
            [-0.56, -0.55, -0.54, -0.53, -0.52, -0.50],
            [-0.165, -0.14, -0.11, -0.06, -0.015, 0.065, 0.11, 0.135],
            range(-180, 180, 15),
        )
    ):
        for k, name in enumerate(NAMES):
            if boundary:
                x = -np.sqrt(
                    [0.55, 0.545, 0.54, 0.53, 0.52, 0.51][j // (8 * 24)] ** 2 - y * y
                )
            pose = np.array([x, y, np.deg2rad(yaw)])
            jobs.append(
                (
                    (25000002 if boundary else 24000000) + 3 * j + k,
                    pose,
                    model(features(pose[:2], pose[2], name)),
                    0.40 if boundary else 0.30,
                )
            )
    with pool(12) as workers:
        rows = list(workers.map(partial(run, diagnostics=True), jobs, chunksize=3))
    scores, status, speed, reserve = map(np.array, zip(*rows))
    p = np.array([j[1] for j in jobs])
    np.savez(
        OUT / ("boundary.npz" if boundary else "reach_check.npz"),
        scores=scores,
        status=status,
        speed=speed,
        reserve=reserve,
        poses=p,
    )
    print(Counter(status))
    for i in np.where(np.isin(status, ["collision", "position", "speed", "torque"]))[0]:
        print(NAMES[i % 3], status[i], p[i], np.linalg.norm(p[i, :2]))


if __name__ == "__main__":
    import sys

    main("--boundary" in sys.argv)
