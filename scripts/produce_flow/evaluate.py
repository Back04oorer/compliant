"""Matched starts for R12 and R13, with all failures retained."""

import argparse
import json
from collections import Counter

import numpy as np

from .bench import base, batch, cases, inputs, latest, pool, stats, suite
from .policy import OUT, load_head

GROUPS = [
    "latest",
    "random",
    "shake",
    "retry",
    "grid",
    "recorded",
    "fresh",
    "holdout",
    "blind",
    "unseen",
    "release_test",
]


def describe(rows):
    good = [r for r in rows if r["ok"]]
    return {
        **stats(rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "arc": sum(r["arc"] for r in rows),
        "fault_seeds": [(r["seed"], r["fault"]) for r in rows if r["fault"]],
        "retried": sum(r["retry"] > 0 for r in rows),
        "recontact": sum(r["recontact"] for r in rows),
        "axis_mean": np.mean([r["axis"] for r in rows], axis=0).tolist(),
        "acc_mean": np.mean([r["acc_axis"] for r in rows], axis=0).tolist(),
        "target_55_to_75": sum(0.55 <= r["distance"] <= 0.75 for r in good),
        "p95_jerk": float(np.percentile([r["jerk"] for r in good], 95))
        if good
        else None,
        "p05_valley": float(np.percentile([r["valley"] for r in good], 5))
        if good
        else None,
    }


def compare(a, b):
    pairs = list(zip(a, b, strict=True))
    if any(x["seed"] != y["seed"] for x, y in pairs):
        raise ValueError("different seeds")
    result = {"r12": describe(a), "r13": describe(b)}
    both = [(x, y) for x, y in pairs if x["ok"] and y["ok"]]
    if both:
        left, right = zip(*both)
        result["paired"] = {"r12": describe(left), "r13": describe(right)}
    return result


def report(groups):
    data = {}
    all_rows = [[], []]
    for group in groups:
        rows = [
            json.loads((OUT / f"{group}_{name}.json").read_text())
            for name in ("r12", "r13")
        ]
        data[group] = compare(*rows)
        if group == "latest":
            data["bananas"] = compare(
                *[[r for r in rr if r["name"] == "banana"] for rr in rows]
            )
        if group == "retry":
            for mode, sl in [
                ("moved", slice(0, 120)),
                ("double", slice(120, 180)),
                ("absent", slice(180, None)),
            ]:
                data[mode] = compare(*(rr[sl] for rr in rows))
        else:
            for full, part in zip(all_rows, rows):
                full.extend(part)
    if all_rows[0]:
        data["normal"] = compare(*all_rows)
        for fruit in sorted({r["name"] for r in all_rows[0]}):
            data[fruit] = compare(
                *[[r for r in side if r["name"] == fruit] for side in all_rows]
            )
    (OUT / "report.json").write_text(json.dumps(data, indent=2))


def evaluate(groups, models, workers):
    starts = base.logs() + latest()[0]
    with pool(workers) as ex:
        for name in models:
            w = None if name == "r12" else load_head(OUT / f"{name}.npz")
            for group in groups:
                jobs = (
                    suite(group)
                    if group != "recheck"
                    else [cases(np.random.default_rng(36347), 240, 45000000)[171]]
                )
                actions = [None] * len(jobs) if w is None else inputs(jobs, starts) @ w
                rows = batch(ex, jobs, actions)
                (OUT / f"{group}_{name}.json").write_text(
                    json.dumps(rows, allow_nan=False, default=lambda o: o.tolist())
                )
                print(group, name, stats(rows), flush=True)
    if set(models) == {"r12", "r13"}:
        report([g for g in groups if g != "recheck"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("groups", nargs="*", default=["recheck", *GROUPS])
    cli.add_argument("--models", nargs="+", default=["r13", "r12"])
    cli.add_argument("--workers", type=int, default=14)
    cli.add_argument("--report", action="store_true")
    args = cli.parse_args()
    if args.report:
        report([g for g in args.groups if g != "recheck"])
    else:
        evaluate(args.groups, args.models, args.workers)
