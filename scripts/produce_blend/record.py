"""Record both physics runs with identical starts and command intervals."""

import argparse
from unittest.mock import patch

import numpy as np

from . import bench
from .policy import OUT, check_base, load, project


def capture(job, base, z):
    env = bench.prev.old.base.r10.env.b
    original = env.run
    log = []

    def run(*args, **kwargs):
        hook = kwargs["capture"]

        def save(t, phase, data):
            log.append((t.d.time, t.d.qpos.copy(), t.d.site_xpos[t.tip].copy(), phase))
            hook(t, phase, data)

        kwargs["capture"] = save
        return original(*args, **kwargs)

    with patch.object(env, "run", run):
        row = bench.run((job, base, z))
    if not row["ok"]:
        raise ValueError((job[0], row["status"]))
    t, q, tip, p = map(np.asarray, zip(*log))
    t = t - t[0]
    if not np.all(np.diff(t) > 0):
        raise ValueError("nonmonotonic sample time")
    velocity = np.stack(
        [(np.interp(t + 0.02, t, x) - np.interp(t - 0.02, t, x)) / 0.04 for x in tip.T],
        axis=1,
    )
    return dict(
        zip(
            ("t", "q", "tip", "phase", "name", "speed", "distance"),
            (
                t,
                q,
                tip,
                p,
                row["name"],
                np.linalg.norm(velocity, axis=1),
                row["distance"],
            ),
            strict=True,
        )
    )


def record(model, items):
    bench.init()
    jobs = bench.suite("latest")
    x = bench.inputs(jobs)
    prior = x @ check_base()
    selected = project(x, load(OUT / f"{model}.npz"))
    for n in items:
        i = n - 1
        both = [capture(jobs[i], prior[i], z) for z in (None, selected[i])]
        # First observation before any command is the same logged start.
        a, b = both
        nt = min(len(a["t"]), len(b["t"]))
        np.testing.assert_allclose(a["t"][:nt], b["t"][:nt], atol=1.0e-8)
        np.savez_compressed(
            OUT / f"pair_{model}_{n}.npz",
            **{f"{j}_{k}": v for j, trial in enumerate(both) for k, v in trial.items()},
        )
        print(n, a["name"], *[round(float(e["t"][-1]), 3) for e in both])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("items", nargs="+", type=int)
    record(**vars(cli.parse_args()))
