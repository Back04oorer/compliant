"""Holdout metrics and paired re-simulation of observed picks, without hardware."""

import json
import multiprocessing as mp
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.produce_side.bench import Bench
from scripts.produce_side.evaluate import angle, corners
from sim.piper_fast_grasp.produce_arc65 import OUT, Arc65, LowArc, MatArc, SmoothArc
from sim.piper_fast_grasp.produce_side import BUDGET, NAMES, Side

from .logs import LOG, attempts
from .train import timings


def init():
    global b, models, clocks, recorded
    b = Bench()
    models = {"r6": Side.trained()}
    recorded = list(attempts(LOG))
    clocks = timings()


def trial(job):
    model, name, seed, strength, timed = job
    if model not in models:
        actor = {"arc": Arc65, "flow": SmoothArc, "mat": MatArc, "selected": LowArc}[
            model.split("_")[0]
        ]
        models[model] = actor.trained(OUT / f"{model}.npz")
    b.a = models[model]
    kw = {}
    if timed == "replay":
        rows, _ = recorded[seed]
        r = rows[0]
        mat = np.array(r["pose"])
        kw["pose"] = [*mat[:2, 3], np.arctan2(mat[1, 0], mat[0, 0])]
        kw["lock_z"] = mat[2, 3] + r["mesh_dz"]
        kw["from_hold"] = r["phase"] == "transfer"
        kw["initial"] = (np.array(r["q_in"]), r["width_in"])
    elif timed == "corner":
        kw["pose"] = corners()[seed % 16]
        kw["shape"] = (seed // 16) % 6
        timed = False
    group = []
    for i, item in enumerate(name):
        r = b.run(
            item,
            seed + i,
            strength,
            measure=True,
            intervals=clocks[(seed + i) % len(clocks)] if timed else None,
            **kw,
        )
        group.append(r)
        if r["hit"]:
            break
        kw["initial"] = b.end
    return group


def flight(r):
    return (
        not r["hit"]
        and r["release"] > 0
        and r["ratio"] < 1
        and r.get("estimated_peak", 1.0) < 1.0
        and r["landed"]
        and r["distance"] > 0.2
        and r["vy"] < 0
        and r["lift"] >= 0.07
        and not r["recontact"]
        and abs(r["cross"]) < 0.5 * r["distance"]
    )


def arc(r):
    return flight(r) and 0.03 <= r["rise"] <= 0.11 and r["vz"] > 0


def stats(data):
    good = [r for r in data if flight(r)]

    def pct(rows, k, scale=1.0):
        vs = [scale * r[k] for r in rows if k in r]
        return np.percentile(vs, [10, 50, 90]).round(3).tolist() if vs else [None] * 3

    return dict(
        n=len(data),
        clean=len(good),
        arc=sum(map(arc, data)),
        on_target=sum(arc(r) and 0.60 <= r["distance"] < 0.70 for r in data),
        hits=dict(Counter(r["hit"] for r in data if r["hit"])),
        recontact=sum(r["recontact"] for r in data),
        cross_abs_cm=pct([{"dx": abs(r["cross"])} for r in good], "dx", 100),
        range_cm=pct(good, "distance", 100),
        rise_cm=pct(good, "rise", 100),
        angle=pct([{"angle": angle(r)} for r in good], "angle"),
        lift_failure=sum(r["lift"] < 0.07 for r in data),
        max_speed_fraction=max(r["ratio"] for r in data),
        max_estimate=max(r.get("estimated_peak", 0) for r in data),
        max_torque_fraction=float(np.max([r["torque"] / BUDGET for r in data])),
        min_clearance=float(np.min([r["clearance"] for r in data])),
        **{
            key: pct(good, key)
            for key in [
                "work",
                "path",
                "motion_s",
                "pick_s",
                "low_s",
                "backswing",
                "jerk_rms",
                "acc_rms",
            ]
        },
    )


def rankscore(r):
    if r["hit"] or r.get("estimated_peak", 1.0) >= 1:
        return -180.0
    if not flight(r):
        return -38.0
    return (
        55
        - 105 * abs(r["distance"] - 0.65)
        - 270 * abs(r["rise"] - 0.06)
        - 26 * abs(r["cross"])
        + 10 * arc(r)
        + 5 * (0.60 <= r["distance"] < 0.70)
        - 0.23 * r["work"]
        - 5 * r["pick_s"]
        - 12 * r["backswing"]
    )


def collect(pool, jobs):
    return [r for chunk in pool.map(trial, jobs, chunksize=3) for r in chunk]


def rank(pool, prefix):
    scores = {}
    for path in sorted(OUT.glob(prefix + "_[0-9]*.npz")):
        rows = collect(
            pool,
            [
                (
                    path.stem,
                    [n],
                    220000 + j,
                    [0.0, 0.0, 0.0, 0.3, 0.55, 1.0][j % 6],
                    j % 6 in [2, 4],
                )
                for n in NAMES
                for j in range(42)
            ],
        )
        scores[path.stem] = {}
        summary = []
        for n in NAMES:
            sample = [r for r in rows if r["name"] == n]
            s = stats(sample)
            s["score"] = float(np.mean([rankscore(r) for r in sample]))
            scores[path.stem][n] = s
            summary.append(
                (
                    s["arc"],
                    s["clean"],
                    s["range_cm"][1],
                    s["rise_cm"][1],
                    round(s["score"], 1),
                    s["hits"],
                )
            )
        print(path.stem, summary, flush=True)
    (OUT / f"{prefix}_scores.json").write_text(json.dumps(scores, indent=2))

    def merit(s):
        return (-sum(s["hits"].values()), s["score"])

    ids = [max(scores, key=lambda key: merit(scores[key][n])) for n in NAMES]
    w = np.stack([np.load(OUT / f"{key}.npz")["theta"][i] for i, key in enumerate(ids)])
    print(ids)
    np.savez(OUT / f"{prefix}_best.npz", theta=w, sources=ids)


def audit(pool, model):
    summary = {}
    for tag, seed, strength, timed in [
        ("corners", 1035200, 1.0, "corner"),
        ("nominal", 1005000, 0.0, False),
        ("recorded_clock", 1015000, 0.0, True),
        ("wide", 1025000, 1.0, False),
    ]:
        jobs = [
            (model, NAMES[i % 3 :] + NAMES[: i % 3], seed + 3 * i, strength, timed)
            for i in range(100)
        ]
        if tag == "corners":
            jobs = [
                (model, [n], seed + 192 * i + j, strength, timed)
                for i, n in enumerate(NAMES)
                for j in range(192)
            ]
        rows = collect(pool, jobs)
        s = summary[tag] = {
            n: stats([r for r in rows if r["name"] == n]) for n in NAMES
        }
        s["total"] = stats(rows)
        s["planned"] = sum(len(j[1]) for j in jobs)
        if tag != "corners":
            trios = [rows[i : i + 3] for i, r in enumerate(rows) if not r["transfer"]]
            s["trios_arc"] = sum(len(t) == 3 and all(map(arc, t)) for t in trios)
        print(model, tag, s["total"], flush=True)
        (OUT / f"{model}_{tag}.json").write_text(json.dumps(rows))
    rows = collect(
        pool,
        [
            (model, [r[0]["fruit"]], i, 0.0, "replay")
            for i, (r, _) in enumerate(attempts(LOG))
        ],
    )
    (OUT / f"{model}_replay.json").write_text(json.dumps(rows, indent=2))
    (OUT / f"{model}_report.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    with ProcessPoolExecutor(
        8, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        if sys.argv[1] == "rank":
            rank(pool, sys.argv[2])
        else:
            for model in sys.argv[1:]:
                audit(pool, model)
