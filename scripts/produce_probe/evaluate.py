"""Paired, deterministic simulation with held-out seeds and a measured start."""

import json
import multiprocessing as mp
import shutil
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import replay, train
from .train import env, p, u


def init():
    global original, probe, weights, record, pose
    train.init()
    original = p.Recovery.trained()
    probe = env.b.a
    original.trim = probe.trim
    weights = {"r9": p.load()}
    b, _ = replay.session()
    mat = np.array(b[0]["pose"])
    pose = [*mat[:2, 3], np.arctan2(mat[1, 0], mat[0, 0])]
    ts = np.array([r["monotonic"] for r in b])
    dt = np.maximum(1, np.diff(np.rint(1000 * (ts - ts[0])).astype(int)))
    record = np.array(b[0]["q_in"]), b[0]["width_in"], dt, True


def trial(job):
    key, seed, scenario, strength = job
    if key not in weights:
        with np.load(u.OUT / (key + ".npz")) as f:
            weights[key] = dict(f)
    j = seed % len(env.starts)
    old = env.starts[j]
    if scenario == "banana":
        env.starts[j] = record
    mode = "normal" if scenario in ("banana", "wide", "raw") else scenario
    env.b.a = original if key == "r9" else probe
    try:
        _, r = train.episode(
            weights[key],
            seed,
            mode,
            strength,
            False,
            pose if scenario == "banana" else None,
            scenario == "raw",
        )
    finally:
        env.starts[j] = old
    return {
        k: r.get(k)
        for k in (
            "name",
            "seed",
            "status",
            "strength",
            "observed",
            "good",
            "arc",
            "fresh",
            "lift",
            "distance",
            "ratio",
            "estimated_peak",
            "hit",
            "commands",
            "stages",
            "probes",
            "carried",
            "gave_up",
            "motion_s",
            "steps",
            "peak_probe",
        )
    }


def summarize(rows):
    dist = [r["distance"] for r in rows if r["good"]]
    return {
        "n": len(rows),
        "good": sum(r["good"] for r in rows),
        "arc": sum(r["arc"] for r in rows),
        "success_first": sum(r["good"] and not r["fresh"] for r in rows),
        "retry": sum(bool(r["fresh"]) for r in rows),
        "twice": sum(len(r["fresh"]) >= 2 for r in rows),
        "opened_loaded": sum(r["gave_up"] for r in rows),
        "swings_without_lift": sum(
            r["status"] == "swing" and r["lift"] < 0.07 for r in rows
        ),
        "hit": sum(bool(r["hit"]) or r["estimated_peak"] >= 1 for r in rows),
        "peak": round(max(r["ratio"] for r in rows), 4),
        "probe_load": round(float(np.mean([r["peak_probe"] or 0.0 for r in rows])), 4),
        "median_m": round(float(np.median(dist)), 3) if dist else None,
        "end": Counter(r["hit"] or r["status"] for r in rows),
    }


def select(pool, keys):
    modes = [
        "normal",
        "normal",
        "moved",
        "double",
        "blocked",
        "absent",
        "shift",
        "normal",
        "raw",
    ]
    data = {}
    for key in keys:
        jobs = [
            (
                key,
                17700000 + i,
                modes[(i // 3) % len(modes)],
                [0.0, 0.0, 0.35, 0.8][i % 4],
            )
            for i in range(135)
        ]
        r = summarize(list(pool.map(trial, jobs, chunksize=2)))
        data[key] = r
        print(key, r, flush=True)

    def score(k):
        r = data[k]
        return (
            r["good"]
            + 0.1 * r["arc"]
            - 8 * r["probe_load"]
            - 10 * r["opened_loaded"]
            - 12 * r["swings_without_lift"]
            - 15 * r["hit"]
        )

    best = max(data, key=score)
    print("selected", best, flush=True)
    shutil.copyfile(u.OUT / (best + ".npz"), u.OUT / "policy.npz")
    (u.OUT / "selection.json").write_text(
        json.dumps({"best": best, "dev": data}, indent=2)
    )


def test(pool):
    report = {}
    for j, (mode, n) in enumerate(
        [
            ("banana", 60),
            ("normal", 180),
            ("moved", 120),
            ("double", 60),
            ("absent", 60),
            ("shift", 90),
            ("blocked", 90),
            ("wide", 180),
            ("raw", 90),
            ("slip", 120),
        ]
    ):
        group = {}
        for key in (
            ("policy", "r9") if mode in ("banana", "normal", "moved") else ("policy",)
        ):
            jobs = [
                (
                    key,
                    18300000 + 1200 * j + i * (3 if mode == "banana" else 1),
                    mode,
                    [0.0, 0.2, 0.45, 0.85][i % 4]
                    if mode == "banana"
                    else float(mode == "wide"),
                )
                for i in range(n)
            ]
            rows = list(pool.map(trial, jobs, chunksize=2))
            group[key] = summarize(rows)
            print(key, mode, group[key], flush=True)
            (u.OUT / f"{key}_{mode}.json").write_text(json.dumps(rows))
        report[mode] = group
    for mode, dr in [("normal", 0.0), ("slip", 0.0), ("wide", 1.0), ("blocked", 0.4)]:
        rows = list(
            pool.map(
                trial,
                [("policy", 20550000 + i, mode, dr) for i in range(150)],
                chunksize=2,
            )
        )
        report["extra_" + mode] = {"policy": summarize(rows)}
        print("extra", mode, report["extra_" + mode]["policy"], flush=True)
        (u.OUT / f"extra_{mode}.json").write_text(json.dumps(rows))
    (u.OUT / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    with ProcessPoolExecutor(
        14, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        if sys.argv[1] == "select":
            select(pool, sys.argv[2:])
        else:
            test(pool)
