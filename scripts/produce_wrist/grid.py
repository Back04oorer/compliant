"""Independent physical stress grid with known noisy poses, without image rendering."""

import argparse
from functools import partial
from itertools import product

import numpy as np

from .policy import CENTER, NAMES, OUT, Network, features
from .rollout import pool, run


def jobs(net):
    grid = np.linspace(-0.15, 0.15, 5)
    for j, (x, y, deg) in enumerate(product(grid, grid, range(-180, 180, 15))):
        xy = CENTER + [x, y]
        yaw = np.deg2rad(deg)
        for k, n in enumerate(NAMES):
            act = net(features(xy, yaw, n))
            yield (23100000 + 3 * j + k, np.r_[xy, yaw], act, 0.18)


def main(checkpoint):
    samples = list(jobs(Network(OUT / checkpoint)))
    with pool() as workers:
        result = list(workers.map(partial(run, diagnostics=True), samples, chunksize=3))
    scores, status, speed, reserve = map(np.array, zip(*result))
    np.savez(
        OUT
        / (
            "grid.npz"
            if checkpoint == "selected.npz"
            else checkpoint.replace(".npz", "_grid.npz")
        ),
        scores=scores,
        status=status,
        speed=speed,
        reserve=reserve,
        poses=np.stack([j[1] for j in samples]),
        actions=np.stack([j[2] for j in samples]),
        seeds=np.array([j[0] for j in samples]),
    )
    print("grid", scores[:, 1:4].sum(0))
    print("position", scores[:, 1].reshape(5, 5, 24, 3).sum((2, 3)))
    print("angle", scores[:, 1].reshape(5, 5, 24, 3).sum((0, 1, 3)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        choices=["selected.npz", "fine.npz", "margin.npz"],
        default="selected.npz",
    )
    main(parser.parse_args().checkpoint)
