"""Final evaluation of the immutable PPO and table-clearance refinement."""

import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import episodes as env
from .evaluate import init, p, stats, trial
from .stress import compare


def final_init():
    init()
    env.b.a.trim = p.load("trim.npz")["trim"]


def evaluate(pool):
    data = {}

    def group(label, jobs):
        rows = list(pool.map(trial, jobs, chunksize=2))
        (p.OUT / f"final_{label}.json").write_text(json.dumps(rows))
        result = stats(rows)
        print(
            label,
            *[
                result[k]
                for k in (
                    "n",
                    "successful",
                    "arc",
                    "recovered",
                    "twice_good",
                    "unsafe_swing",
                    "failures",
                )
            ],
            flush=True,
        )
        data[label] = dict(
            all=result,
            **{n: stats([r for r in rows if r["name"] == n]) for n in p.NAMES},
        )

    group(
        "regression",
        [
            ("policy", r["seed"], "normal", r["strength"], -0.41, r["observed"])
            for f in ["corners", "stress"]
            for r in (
                json.loads((p.OUT / (f + ".json")).read_text())
                if f == "corners"
                else json.loads((p.OUT / (f + ".json")).read_text())["-41"]
            )
            if r["hit"] == "collision"
        ],
    )
    for j, (mode, count) in enumerate(
        [
            ("normal", 300),
            ("moved", 300),
            ("double", 150),
            ("shift", 150),
            ("blocked", 150),
            ("absent", 90),
            ("wide", 300),
        ]
    ):
        group(
            mode,
            [
                (
                    "policy",
                    8061000 + 1200 * j + i,
                    "normal" if mode == "wide" else mode,
                    float(mode == "wide"),
                    -0.41,
                    None,
                )
                for i in range(count)
            ],
        )
    corners = [
        (x, y, yaw)
        for x in [-0.56, -0.26]
        for y in [-0.165, 0.135]
        for yaw in [-0.4, 0.4, np.pi - 0.4, np.pi + 0.4]
    ]
    group(
        "corners",
        [
            ("policy", 8172000 + 3 * j + i, "normal", dr, -0.41, pose)
            for j, (pose, dr) in enumerate(
                (a, b) for a in corners for b in [0.0, 0.3, 0.65, 1.0]
            )
            for i in range(3)
        ],
    )
    for center in [-42, -41, -40, -39, -37, -34, -32]:
        group(
            f"x{center}",
            [
                ("policy", 8190000 + i, "normal", 0.0, center / 100, None)
                for i in range(300)
            ],
        )
    (p.OUT / "final_report.json").write_text(json.dumps(data, indent=2))
    compare(pool, [-41, -40, -39], 7332000, "final_stress.json")


if __name__ == "__main__":
    with ProcessPoolExecutor(
        14, mp_context=mp.get_context("spawn"), initializer=final_init
    ) as pool:
        evaluate(pool)
