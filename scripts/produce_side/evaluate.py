"""Rank per-fruit PPO heads, then audit on independent trials and transfers."""

import json
import math
import multiprocessing as mp
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from sim.piper_fast_grasp.produce_side import BUDGET, NAMES, OUT, SPEED

from .bench import CENTER, HALF, Bench


def angle(r):
    return math.degrees(math.atan2(r["vz"], math.hypot(r["vy"], r["vx"])))


def clean(r):
    return (
        not r["hit"]
        and r["landed"]
        and r["lift"] >= 0.07
        and not r["recontact"]
        and r["distance"] > 0
        and r["vy"] < 0
        and abs(r["cross"]) <= 0.5 * r["distance"]
        and abs(angle(r)) <= 15
        and r["rise"] <= 0.02
    )


def summary(rows):
    ok = [r for r in rows if clean(r)]
    flew = [r for r in rows if r["landed"] and r["lift"] >= 0.07]

    def percent(data, metric):
        if not data:
            return None
        return np.percentile([metric(r) for r in data], [10, 50, 90]).round(2).tolist()

    peak = np.max([r["peak"] for r in rows], axis=0)
    return {
        "n": len(rows),
        "ok": len(ok),
        "flew": len(flew),
        "recontact": sum(r["recontact"] for r in rows),
        "hits": dict(Counter(r["hit"] for r in rows if r["hit"])),
        "clean_cm": percent(ok, lambda r: 100 * r["distance"]),
        "clean_rise_cm": percent(ok, lambda r: 100 * r["rise"]),
        "clean_height_cm": percent(ok, lambda r: 100 * r["height"]),
        "all_flights_cm": percent(flew, lambda r: 100 * r["distance"]),
        "all_flights_angle": percent(flew, angle),
        "all_flights_rise_cm": percent(flew, lambda r: 100 * r["rise"]),
        "effective_cm": sum(100 * r["distance"] for r in ok) / len(rows),
        "max_fraction": float(max(peak / SPEED)),
        "max_sim_torque_fraction": float(np.max([r["torque"] / BUDGET for r in rows])),
        "peak": peak.round(4).tolist(),
        "min_radians": np.min([r["clearance"] for r in rows], axis=0).round(5).tolist(),
        "torque": np.max([r["torque"] for r in rows], axis=0).round(3).tolist(),
    }


def init():
    global bench, heads
    bench = Bench()
    heads = {}


def weights(step):
    if step not in heads:
        with np.load(OUT / f"{step}.npz") as file:
            heads[step] = file["theta"]
    return heads[step]


def trial(job):
    step, names, seed, strength = job
    start = None
    rows = []
    for j, name in enumerate(names):
        row = bench.run(name, seed + j, strength, weights(step), initial=start)
        rows.append(row)
        if row["hit"]:
            break
        start = bench.end
    return rows


def collect(pool, step, n, seed, strengths, chain=False):
    jobs = [
        (
            step,
            (NAMES[i:] + NAMES[:i]) if chain else [name],
            seed + j * (3 if chain else 1),
            strengths[j % len(strengths)],
        )
        for i, name in enumerate(NAMES)
        for j in range(n)
        if not chain or j % 3 == i
    ]
    return [r for rows in pool.map(trial, jobs, chunksize=3) for r in rows]


STAGES = {
    "rank": ("step", "round1"),
    "refine": ("feedback", "round2"),
    "adaptive": ("adaptive", "round3"),
    "select": ("edges", "selected"),
}


def corners():
    return [
        [*(CENTER + HALF * [x, y]), yaw + rev]
        for x, y, yaw, rev in product((-1, 1), (-1, 1), (-0.4, 0.4), (0.0, np.pi))
    ]


def rank(pool, stage):
    stats = {}
    prefix, out = STAGES[stage]
    for path in sorted(OUT.glob(prefix + "_*.npz")):
        if stage == "select":
            rows = collect(pool, path.stem, 90, 355000, [0.0, 0.0, 0.65, 1.0, 1.0, 1.0])
            jobs = [
                (path.stem, name, 370000 + i, pose, None, False)
                for i, (name, pose) in enumerate(product(NAMES, corners() * 2))
            ]
            rows.extend(pool.map(geometry, jobs, chunksize=3))
        elif stage == "adaptive":
            rows = collect(
                pool, path.stem, 120, 300000, [0.0, 0.0, 0.65, 1.0, 1.0, 1.0]
            )
        else:
            rows = collect(pool, path.stem, 72, 204000, [0.0, 0.0, 0.5, 0.75, 1.0, 1.0])
        stats[path.stem] = {
            name: summary([r for r in rows if r["name"] == name]) for name in NAMES
        }
        for name, s in stats[path.stem].items():
            print(
                path.stem,
                name,
                s["ok"],
                s["flew"],
                s["recontact"],
                s["hits"],
                s["clean_cm"],
                s["all_flights_angle"],
                round(s["max_fraction"], 3),
                flush=True,
            )
    (OUT / f"{prefix}_scores.json").write_text(json.dumps(stats, indent=2))

    def score(s):
        return (-sum(s["hits"].values()), s["effective_cm"] + 35 * s["ok"] / s["n"])

    best = [max(stats, key=lambda step: score(stats[step][name])) for name in NAMES]
    theta = np.stack(
        [np.load(OUT / f"{step}.npz")["theta"][i] for i, step in enumerate(best)]
    )
    print(best)
    np.savez(OUT / f"{out}.npz", theta=theta, sources=best)


def audit(pool, step):
    report = {}
    all_rows = []
    for tag, strength, seed, chain in [
        ("nominal", 0.0, 941000, False),
        ("wide", 1.0, 972000, False),
        ("transfer", 1.0, 979000, True),
    ]:
        rows = collect(pool, step, 200, seed, [strength], chain)
        all_rows.extend(rows)
        (OUT / f"{step}_{tag}.json").write_text(json.dumps(rows))
        report[tag] = {
            name: summary([r for r in rows if r["name"] == name]) for name in NAMES
        }
        report[tag]["total"] = summary(rows)
        if chain:
            report[tag]["from_hold"] = summary([r for r in rows if r["transfer"]])
            successes = Counter((r["seed"] - seed) // 3 for r in rows if clean(r))
            report[tag]["all_three"] = sum(count == 3 for count in successes.values())
        print(tag, report[tag]["total"], flush=True)
    if step == "selected":
        for tag, rows in stress(pool):
            report[tag] = summary(rows)
            if tag == "tray":
                report[tag]["first_contact_includes_base"] = sum(
                    "tray_base" in r.get("landing", []) for r in rows
                )
            all_rows.extend(rows)
        report["all"] = summary(all_rows)
        report["sources"] = np.load(OUT / "selected.npz")["sources"].tolist()
    (OUT / f"{step}_report.json").write_text(json.dumps(report, indent=2))


def geometry(job):
    step, name, seed, pose, shape, tray = job
    return bench.run(
        name,
        seed,
        0.0 if tray else 1.0,
        weights(step),
        pose=pose,
        shape=shape,
        tray=tray,
    )


def stress(pool):
    for tag, jobs in (
        (
            "corners",
            [
                ("selected", name, seed + i, pose, shape, False)
                for seed in (834000, 989000)
                for i, (name, pose, shape) in enumerate(
                    product(NAMES, corners(), range(6))
                )
            ],
        ),
        (
            "tray",
            [
                ("selected", name, 998000 + i, None, 0, True)
                for name in NAMES
                for i in range(100)
            ],
        ),
    ):
        rows = list(pool.map(geometry, jobs, chunksize=3))
        print(tag, summary(rows))
        if tag == "tray":
            print(
                "First contact", Counter(n for r in rows for n in r.get("landing", []))
            )
        (OUT / f"selected_{tag}.json").write_text(json.dumps(rows))
        yield tag, rows


if __name__ == "__main__":
    with ProcessPoolExecutor(
        6, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        if len(sys.argv) == 2 and sys.argv[1] in STAGES:
            rank(pool, sys.argv[1])
        elif sys.argv[1:] == ["stress"]:
            list(stress(pool))
        else:
            audit(pool, sys.argv[1] if sys.argv[1:] else "selected")
