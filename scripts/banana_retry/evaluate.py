"""Same test conditions for all ablations. Full trajectories, no training cutoffs."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .recording import OUT
from .rollout import Experiment
from .train import measures


def init():
    global ex
    ex = Experiment()


def run(job):
    model, seed, shape, x, jitter = job
    return dict(
        model=model, seed=seed, shape=shape, **ex.trial(x, seed, shape, jitter=jitter)
    )


def evaluate(jitter):
    with np.load(OUT / "selected.npz") as f:
        x = f["residual_mm"]
    candidates = {
        "base": x * 0,
        "pose_only": np.r_[x[:3], np.zeros(5)],
        "jaw_only": np.r_[np.zeros(3), x[3:]],
        "ppo": x,
    }
    cases = [(0, 0)] + [(53000 + i * 6 + j, j) for i in range(40) for j in range(6)]
    # Rotate shape independently from the anchor-pose subset.
    cases = [(seed, (j + i // 6) % 6) for i, (seed, j) in enumerate(cases)]
    if jitter:
        cases = [(0, 0)] + [(64000 + i, (i + i // 6) % 6) for i in range(96)]
        candidates = {k: candidates[k] for k in ("base", "ppo")}
    with ProcessPoolExecutor(
        12, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        result = list(
            pool.map(
                run,
                [(k, s, j, p, jitter) for k, p in candidates.items() for s, j in cases],
            )
        )
    (OUT / ("jitter.json" if jitter else "comparison.json")).write_text(
        json.dumps(result, allow_nan=False)
    )
    for k in candidates:
        trials = [r for r in result if r["model"] == k]
        print(k, trials[0], measures(trials[1:]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jitter", action="store_true")
    evaluate(parser.parse_args().jitter)
