"""Re-run selected successful pairs with packet timing and seed-specific geometry."""

import argparse

import numpy as np

from scripts.produce_blend.record import capture

from . import bench
from .policy import OUT, load


def record(model, items, natural=False):
    bench.init()
    jobs = bench.suite("test" if natural else "retry")
    tag = f"{model}_natural" if natural else model
    x, p, z = bench.actions(jobs)
    actions = x @ load(OUT / f"{model}.npz")
    for n in items:
        i = n - 1
        job = jobs[i]
        pair = []
        for action in [None, actions[i]]:
            bench.legacy.actor.recovery_action = action
            row = capture(job, p[i], z[i])
            row["open"] = np.flatnonzero(
                np.isin(row["phase"], ["reopen", "observe"])
                & np.r_[False, row["phase"][:-1] == "probe"]
            )
            if not len(row["open"]):
                raise ValueError("no retry")
            pair.append(row)
        a, b = pair
        k = a["open"][0]
        np.testing.assert_equal(b["open"][0], k)
        np.testing.assert_allclose(a["q"][:k], b["q"][:k], atol=1e-8)
        end = min(len(a["t"]), len(b["t"]))
        np.testing.assert_allclose(a["t"][:end], b["t"][:end], atol=1e-8)
        shape = int(np.random.default_rng(job[0]).integers(6)) if job[3] else 0
        np.savez_compressed(
            OUT / f"pair_{tag}_{n}.npz",
            shape=shape,
            seed=job[0],
            **{f"{j}_{k}": v for j, trial in enumerate(pair) for k, v in trial.items()},
        )
        print(
            n,
            a["name"],
            *[len(e["open"]) for e in pair],
            *[round(e["t"][-1], 3) for e in pair],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--natural", action="store_true")
    parser.add_argument("items", type=int, nargs="+")
    record(**vars(parser.parse_args()))
