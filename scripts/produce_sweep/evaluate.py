"""Paired MuJoCo physics audit, including failed and absent pickups."""

import argparse
import json
from collections import Counter

import numpy as np

from scripts.produce_flow.evaluate import GROUPS as PRIOR

from .bench import batch, inputs, pool, stats, suite
from .policy import OUT, load

GROUPS = [
    "edge",
    "latest",
    "grid",
    "retry",
    *[g for g in PRIOR if g not in ("grid", "latest", "retry")],
    "new",
]


def describe(rows):
    good = [r for r in rows if r["ok"]]
    return {
        **stats(rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "fault_seeds": [[r["seed"], r["fault"]] for r in rows if r["fault"]],
        "medians": {
            k: float(np.median([r[k] for r in good]))
            for k in (
                "back",
                "fraction",
                "drop",
                "close",
                "idle",
                "total",
                "distance",
                "tippeak",
            )
        }
        if good
        else {},
        "axis": np.mean([r["axis"] for r in rows], axis=0).tolist(),
        "forces": np.max([r["forces"] for r in rows], axis=0).tolist(),
        "peaks": np.max([r["peak"] for r in rows], axis=0).tolist(),
    }


def compare(a, b):
    pairs = list(zip(a, b, strict=True))
    if any(x["seed"] != y["seed"] for x, y in pairs):
        raise ValueError("unpaired seeds")
    both = [(x, y) for x, y in pairs if x["ok"] and y["ok"]]
    result = {"r13": describe(a), "r14": describe(b)}
    if both:
        left, right = zip(*both)
        result["paired"] = {"r13": describe(left), "r14": describe(right)}
    return result


def report(groups=GROUPS, model="r14"):
    data = {}
    allrows = [[], []]
    for group in groups:
        records = [
            json.loads((OUT / f"{group}_{m}.json").read_text()) for m in ("r13", model)
        ]
        data[group] = compare(*records)
        if group == "retry":
            for k, sl in [
                ("moved", slice(0, 120)),
                ("double", slice(120, 180)),
                ("absent", slice(180, None)),
            ]:
                data[k] = compare(*(r[sl] for r in records))
        elif group != "edge":
            for full, rows in zip(allrows, records):
                full.extend(rows)
    if allrows[0]:
        data["normal"] = compare(*allrows)
        for n in ("banana", "carrot", "lemon"):
            data[n] = compare(
                *[[r for r in full if r["name"] == n] for full in allrows]
            )
    (OUT / f"report_{model}.json").write_text(
        json.dumps(data, indent=2, allow_nan=False)
    )
    return data


def evaluate(groups, models, workers):
    with pool(workers) as ex:
        for model in models:
            w = None if model == "r13" else load(OUT / f"{model}.npz")
            for group in groups:
                jobs = suite(group)
                rows = batch(
                    ex, jobs, [None] * len(jobs) if w is None else inputs(jobs) @ w
                )
                (OUT / f"{group}_{model}.json").write_text(
                    json.dumps(rows, allow_nan=False, default=lambda o: o.tolist())
                )
                s = stats(rows)
                print(
                    group,
                    model,
                    s["ok"],
                    s["n"],
                    s["faults"],
                    *[
                        s[k]
                        for k in (
                            "close",
                            "idle",
                            "back",
                            "drop",
                            "fraction",
                            "distance",
                            "launch",
                            "tip_jerk",
                            "guard",
                            "torque",
                        )
                    ],
                    flush=True,
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("groups", nargs="*", default=GROUPS)
    cli.add_argument("--models", nargs="+", required=True)
    cli.add_argument("--workers", type=int, default=14)
    cli.add_argument("--report", action="store_true")
    args = cli.parse_args()
    if not args.report:
        evaluate(args.groups, args.models, args.workers)
    if args.report or "r13" in args.models:
        for m in args.models:
            if m != "r13":
                report(args.groups, m)
