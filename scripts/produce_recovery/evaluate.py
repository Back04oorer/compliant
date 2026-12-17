"""Disjoint dev, recovery, corner and matched 30x30 placement trials."""

import json
import multiprocessing as mp
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import episodes as env
from .episodes import p


def init():
    global policies
    env.init()
    policies = {}


def trial(args):
    model, seed, mode, strength, center, pose = args
    if model not in policies:
        policies[model] = p.load(model + ".npz")
    c = np.array([center, -0.015])
    pi = p.Policy(policies[model])
    r, _ = env.run(seed, mode, pi, strength, c, pose)
    return {
        k: r.get(k)
        for k in (
            "name",
            "mode",
            "seed",
            "shape",
            "strength",
            "status",
            "commands",
            "stamps",
            "fresh",
            "observed",
            "delta",
            "lift",
            "rise",
            "ratio",
            "estimated_peak",
            "hit",
            "landed",
            "distance",
            "cross",
            "arc",
            "good",
            "recontact",
            "motion_s",
            "pick_s",
            "clearance",
            "torque",
            "steps",
        )
    }


def stats(rows):
    n = len(rows)
    if not n:
        return {"n": 0}

    def med(name):
        v = [r[name] for r in rows if r["good"] and r.get(name) != None]
        return round(float(np.median(v)), 4) if v else None

    return {
        "n": n,
        "successful": sum(r["good"] for r in rows),
        "arc": sum(r["arc"] for r in rows),
        "held": sum(r["lift"] >= 0.07 for r in rows),
        "reacquired": sum(bool(r["fresh"]) for r in rows),
        "recovered": sum(bool(r["fresh"]) and r["good"] for r in rows),
        "twice": sum(len(r["fresh"]) >= 2 for r in rows),
        "twice_good": sum(len(r["fresh"]) >= 2 and r["good"] for r in rows),
        "unsafe_swing": sum(r["status"] == "swing" and r["lift"] < 0.07 for r in rows),
        "recontact": sum(r["recontact"] for r in rows),
        "failures": Counter(
            r["hit"] or r["status"] for r in rows if r["hit"] or r["status"] != "swing"
        ),
        "peak": max(r["ratio"] for r in rows),
        "est": max(r["estimated_peak"] or 0 for r in rows),
        "margin": min(min(r["clearance"]) for r in rows),
        "distance": med("distance"),
        "rise": med("rise"),
        "pick_s": med("pick_s"),
    }


def select(pool):
    table = {}
    for k in range(0, 81, 10):
        name = f"ppo_{k:03d}"
        jobs = [
            (
                name,
                3451002 + 60 * j + i,
                mode,
                [0.0, 0.2, 0.0, 0.6, 0.95][i % 5],
                -0.41,
                None,
            )
            for j, mode in enumerate(
                ["normal", "moved", "double", "shift", "blocked", "absent"]
            )
            for i in range(30)
        ]
        rows = list(pool.map(trial, jobs, chunksize=2))
        a = stats(rows)
        a["faults"] = sum(
            bool(r["hit"]) or r["status"] in ("expired", "release") for r in rows
        )
        a["unexpected"] = sum(bool(r["fresh"]) for r in rows if r["mode"] == "absent")
        a["score"] = (
            a["successful"]
            + 0.3 * a["arc"]
            + 0.35 * a["twice_good"]
            - 5 * a["faults"]
            - 6 * a["unsafe_swing"]
            - 10 * a["unexpected"]
        )
        print(
            name,
            [
                a[v]
                for v in ("score", "successful", "arc", "twice_good", "unsafe_swing")
            ],
            a["failures"],
            flush=True,
        )
        table[name] = a
    chosen = max(table, key=lambda n: table[n]["score"])
    print("selected", chosen, flush=True)
    (p.OUT / "selection.json").write_text(
        json.dumps({"chosen": chosen, "validation": table}, indent=2)
    )
    np.savez(p.OUT / "policy.npz", **p.load(chosen + ".npz"))


def evaluate(pool):
    data = {}

    def group(label, jobs):
        rows = list(pool.map(trial, jobs, chunksize=2))
        (p.OUT / (label + ".json")).write_text(json.dumps(rows))
        stats_all = stats(rows)
        print(
            label,
            *[
                stats_all[k]
                for k in [
                    "n",
                    "successful",
                    "arc",
                    "recovered",
                    "twice_good",
                    "unsafe_swing",
                    "failures",
                ]
            ],
            flush=True,
        )
        data[label] = dict(
            all=stats_all,
            **{n: stats([r for r in rows if r["name"] == n]) for n in p.NAMES},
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
                    5712000 + 1200 * j + i,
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
            ("policy", 5910000 + 3 * j + i, "normal", dr, -0.41, pose)
            for j, (pose, dr) in enumerate(
                (a, b) for a in corners for b in [0.0, 0.3, 0.65, 1.0]
            )
            for i in range(3)
        ],
    )
    # Same random draws translated in X, each trial includes a calibrated start.
    for center in [-42, -41, -40, -39, -37, -34, -32]:
        group(
            f"x{center}",
            [
                ("policy", 6144000 + i, "normal", 0.0, center / 100, None)
                for i in range(270)
            ],
        )
    (p.OUT / "report.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    with ProcessPoolExecutor(
        14, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        if "select" in sys.argv:
            select(pool)
        if "test" in sys.argv:
            evaluate(pool)
