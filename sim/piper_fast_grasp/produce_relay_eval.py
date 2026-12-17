"""Held-out mixed sequences. A stopped run stays stopped and remains in the denominator."""

import argparse
import json
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .produce_continuous import fast
from .produce_relay import Feeder, Relay, ppo, run


def session(job):
    path, seed, count = job
    t = Relay(seed, path)
    rows = []
    failure = None
    try:
        for item in run(t, Feeder(ppo.NAMES, count)):
            rows.append(asdict(item))
    except (RuntimeError, fast.SpeedLimit) as e:
        failure = "speed" if isinstance(e, fast.SpeedLimit) else str(e)
    return {
        "seed": seed,
        "requested": count,
        "peak": t.peak,
        "clock": t.clock,
        "rows": rows,
        "failure": failure,
    }


def summarize(runs):
    rows = [row for r in runs for row in r["rows"]]
    ok = [row for row in rows if row["status"] == "ok"]
    pairs = [(a, b) for r in runs for a, b in zip(r["rows"], r["rows"][1:])]

    def med(values):
        return round(float(np.median(values)), 3) if values else None

    counts = {}
    for name in ppo.NAMES:
        group = [row for row in ok if row["name"] == name]
        counts[name] = {
            "landed": len(group),
            "high": sum(r["rise_m"] >= 0.1 for r in group),
            "rise_cm": med([100 * r["rise_m"] for r in group]),
        }
    return {
        "sessions": len(runs),
        "requested": sum(r["requested"] for r in runs),
        "completed": len(rows),
        "outcomes": dict(Counter(r["status"] for r in rows)),
        "stops": dict(Counter(r["failure"] for r in runs if r["failure"])),
        "peak": max(r["peak"] for r in runs),
        "high": sum(r["rise_m"] >= 0.1 for r in ok),
        "rise_cm": med([100 * r["rise_m"] for r in ok]),
        "pitch": med([r["pitch"] for r in ok]),
        "error_cm": med([r["error_cm"] for r in ok]),
        "pairs": len(pairs),
        "direct": sum(b["direct_transfer"] for a, b in pairs),
        "overlap": sum(
            a["following"] == b["uid"] and a["transition"] < a["impact"]
            for a, b in pairs
        ),
        "transition_ms": med(
            [
                10 * (a["transition"] - a["released"])
                for a, b in pairs
                if a["transition"]
            ]
        ),
        "interval_ms": med([10 * (b["released"] - a["released"]) for a, b in pairs]),
        "by_name": counts,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--seed", type=int, default=890000)
    p.add_argument("--sessions", type=int, default=64)
    p.add_argument("--count", type=int, default=6)
    args = p.parse_args()
    jobs = [(args.weights, args.seed + i, args.count) for i in range(args.sessions)]
    with ProcessPoolExecutor(12, mp_context=mp.get_context("fork")) as pool:
        results = list(pool.map(session, jobs))
    summary = summarize(results)
    print(json.dumps(summary, indent=2))
    with args.report.open("x") as f:
        json.dump(
            {"weights": str(args.weights), "summary": summary, "runs": results},
            f,
            indent=2,
        )
