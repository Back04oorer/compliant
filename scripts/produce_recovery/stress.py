"""Matched placements on the edges and at the exact range boundaries."""

import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .evaluate import init, p, stats, trial


def compare(pool, centers, seed, filename):
    data = {}
    for x in centers:
        c = x / 100
        poses = [
            (c + dx, y, a)
            for dx in (-0.15, 0.15)
            for y in (-0.165, -0.015, 0.135)
            for a in [-0.4, 0.0, 0.4, np.pi - 0.4, np.pi, np.pi + 0.4]
        ]
        pairs = [(pose, d) for pose in poses for d in [0.0, 0.3, 1.0]]
        jobs = [
            ("policy", seed + 3 * j + i, "normal", d, c, pose)
            for j, (pose, d) in enumerate(pairs)
            for i in range(3)
        ]
        rows = list(pool.map(trial, jobs, chunksize=2))
        a = stats(rows)
        print(
            x,
            a["successful"],
            a["unsafe_swing"],
            a["recontact"],
            a["failures"],
            flush=True,
        )
        data[str(x)] = rows
    (p.OUT / filename).write_text(json.dumps(data))


if __name__ == "__main__":
    with ProcessPoolExecutor(
        14, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        if "final" in sys.argv:
            compare(pool, [-41, -40, -39], 7332000, "final_stress.json")
        else:
            compare(pool, [-42, -41, -40, -39, -37], 6930000, "stress.json")
