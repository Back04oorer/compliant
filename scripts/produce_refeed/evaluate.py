"""A/B holdouts using the same poses, clock traces and simulated feedback."""

import json
import multiprocessing as mp
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.produce_arc65.evaluate import arc, flight
from scripts.produce_side.bench import Bench
from sim.piper_fast_grasp.produce_refeed import LowArc, Refeed
from sim.piper_fast_grasp.produce_side import BUDGET, NAMES

from .diagnose import LOG, OUT, attempts


def init():
    global b, models, records
    b = Bench()
    models = {"r7": LowArc.trained(), "r8": Refeed.trained()}
    records = list(attempts(LOG))


def job(args):
    model, item, seed, mode = args
    b.a = actor = models[model]
    kw = {}
    if mode == "recorded":
        rows, _ = records[seed]
        first = rows[0]
        mat = np.array(first["pose"])
        kw["pose"] = [*mat[:2, 3], np.arctan2(mat[1, 0], mat[0, 0])]
        kw["lock_z"] = mat[2, 3] + first["mesh_dz"]
        kw["initial"] = (np.array(first["q_in"]), first["width_in"])
        kw["from_hold"] = first["phase"] == "transfer"
        times = np.array([r["monotonic"] for r in rows])
        kw["intervals"] = np.maximum(
            1, np.diff(np.rint(1000 * (times - times[0])).astype(int))
        )
    elif mode == "timed":
        rows, _ = records[seed % len(records)]
        times = np.array([r["monotonic"] for r in rows])
        kw["intervals"] = np.maximum(
            1, np.diff(np.rint(1000 * (times - times[0])).astype(int))
        )
    result = []
    for i, name in enumerate(item):
        actor.retry = mode == "retry"

        def sense(t, _phase, _row, actor=actor):
            actor.effort = float(t.d.actuator_force[7])

        actor.effort = 0.0
        r = b.run(
            name,
            seed + i,
            float(mode in ["wide", "retry"]),
            measure=True,
            capture=sense,
            **kw,
        )
        if model == "r8" and not r["hit"] and "outcome" not in actor.timing:
            r["hit"] = "unfinished"
        r["outcome"] = actor.timing.get("outcome", "swing") if not r["hit"] else "fault"
        r["why"] = actor.timing.get("why")
        r["close_z"] = actor.timing.get("close_z")
        result.append(r)
        if r["hit"]:
            break
        kw["initial"] = b.end
    return result


def stats(rows):
    def median(k):
        values = [r[k] for r in rows if k in r and r[k] is not None and flight(r)]
        return round(float(np.median(values)), 4) if values else None

    return dict(
        n=len(rows),
        swing=sum(r["outcome"] == "swing" for r in rows),
        low_lift_swing=sum(r["outcome"] == "swing" and r["lift"] < 0.07 for r in rows),
        clean=sum(map(flight, rows)),
        arc=sum(map(arc, rows)),
        hits=Counter(r["hit"] for r in rows if r["hit"]),
        misses=Counter(r["why"] for r in rows if r["why"]),
        peak=max(r["ratio"] for r in rows),
        estimated_peak=max(r.get("estimated_peak", 0) for r in rows),
        torque=float(np.max([r["torque"] / BUDGET for r in rows])),
        **{
            k: median(k)
            for k in [
                "close_z",
                "close_ticks",
                "pick_s",
                "motion_s",
                "distance",
                "rise",
            ]
        },
    )


def evaluate(pool, model):
    report = {}
    for mode, seed in [
        ("recorded", 0),
        ("nominal", 1110000),
        ("timed", 1120000),
        ("wide", 1130000),
        ("retry", 1140000),
    ]:
        if mode == "retry" and model == "r7":
            continue
        jobs = [
            (model, NAMES[i % 3 :] + NAMES[: i % 3], seed + 3 * i, mode)
            for i in range(100)
        ]
        if mode == "recorded":
            jobs = [
                (model, [r[0]["fruit"]], i, mode)
                for i, (r, _) in enumerate(attempts(LOG))
            ]
        rows = [r for group in pool.map(job, jobs, chunksize=2) for r in group]
        (OUT / f"{model}_{mode}.json").write_text(json.dumps(rows))
        report[mode] = {n: stats([r for r in rows if r["name"] == n]) for n in NAMES}
        report[mode]["total"] = stats(rows)
        print(model, mode, report[mode]["total"], flush=True)
    (OUT / f"{model}_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    with ProcessPoolExecutor(
        10, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        for model in sys.argv[1:]:
            evaluate(pool, model)
