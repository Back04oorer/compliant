"""Fresh poses for a last paired comparison, including logged command jitter."""

import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .evaluate import OUT, init, measures, run

if __name__ == "__main__":
    x = np.load(OUT / "selected.npz")["residual_mm"]
    cases = [(70100 + i, (i + i // 6) % 6, i % 2 == 1) for i in range(192)]
    jobs = [
        (k, seed, shape, p, j)
        for k, p in [("base", 0 * x), ("ppo", x)]
        for seed, shape, j in cases
    ]
    with ProcessPoolExecutor(
        12, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        results = list(pool.map(run, jobs))
    for r, job in zip(results, jobs, strict=True):
        r["jitter"] = job[-1]
    (OUT / "holdout.json").write_text(json.dumps(results, allow_nan=False))
    for k in ("base", "ppo"):
        print(k, measures([r for r in results if r["model"] == k]))
