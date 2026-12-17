"""Matched benchmark. Only the independently seeded 'test' group is held out."""

import argparse
import json
from collections import Counter

import numpy as np

from . import bench
from .policy import OUT, check_base, load, project, save


def suite(group):
    if group == "dev":
        return bench.cases(np.random.default_rng(7842), 600, 77500000)
    if group == "test":
        return bench.cases(np.random.default_rng(932711), 1500, 84000000)
    if group == "extra":
        return bench.cases(np.random.default_rng(711381), 1200, 88000000)
    if group == "history":
        return bench.suite("edge") + [bench.suite("new")[733]]
    return bench.suite(group)


def write(name, obj):
    (OUT / f"{name}.json").write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=lambda o: o.tolist())
    )


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def summary(rows):
    s = bench.stats(rows)
    s.update(
        status=dict(Counter(r["status"] for r in rows)),
        hard=[
            [r["seed"], r["fault"]] for r in rows if r["fault"] not in ("", "unsettled")
        ],
        attempts=sum(int(r["retry"] > 0) for r in rows),
        wrist_cmd=float(np.mean([r["axis"][6] for r in rows])),
        guarded=sum(int(r["guard"] >= 1) for r in rows),
        tip_p95=float(np.percentile([r["tip_jerk"] for r in rows], 95)),
    )
    return s


def compare(a, b):
    pairs = list(zip(a, b, strict=True))
    if any((x["seed"], x["name"]) != (y["seed"], y["name"]) for x, y in pairs):
        raise ValueError("unpaired cases")
    out = {"r14c": summary(a), "r15": summary(b)}
    both = [pair for pair in pairs if all(r["ok"] for r in pair)]
    if both:
        u, v = zip(*both)
        out["paired"] = {"r14c": summary(u), "r15": summary(v)}
    return out


def report(groups, model):
    data = {}
    normal = [[], []]
    for g in groups:
        pair = [read(f"{g}_{m}") for m in ("r14c", model)]
        data[g] = compare(*pair)
        if g == "retry":
            for k, sl in [("moved", slice(0, 180)), ("absent", slice(180, None))]:
                data[k] = compare(*(rows[sl] for rows in pair))
        elif g not in ("history", "edge"):
            for full, r in zip(normal, pair):
                full.extend(r)
    if normal[0]:
        data["normal"] = compare(*normal)
        for n in ("carrot", "banana", "lemon"):
            sub = [[r for r in rows if r["name"] == n] for rows in normal]
            if sub[0]:
                data[n] = compare(*sub)
    write(f"report_{model}", data)
    return data


def evaluate(groups, models, workers=15):
    prior = check_base()
    with bench.pool(workers) as ex:
        for group in groups:
            jobs = suite(group)
            x = bench.inputs(jobs)
            for m in models:
                z = None if m == "r14c" else project(x, load(OUT / f"{m}.npz"))
                rows = bench.batch(ex, jobs, x @ prior, z)
                write(f"{group}_{m}", rows)
                s = summary(rows)
                print(
                    group,
                    m,
                    s["ok"],
                    s["n"],
                    s["veto"],
                    s["faults"],
                    s["hard"][:3],
                    *[
                        s[k]
                        for k in (
                            "close",
                            "entry",
                            "notch",
                            "drop",
                            "lateral",
                            "turn",
                            "tip_jerk",
                            "distance",
                            "total",
                            "guard",
                        )
                    ],
                    flush=True,
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("groups", nargs="+")
    cli.add_argument("--models", nargs="+", required=True)
    cli.add_argument("--workers", type=int, default=15)
    cli.add_argument("--report", action="store_true")
    cli.add_argument("--combine", action="store_true")
    args = cli.parse_args()
    if args.combine:
        save(
            OUT / "combined.npz",
            np.column_stack([load(OUT / f"{m}.npz") for m in ("touch", "stroke")]),
        )
    if not args.report:
        evaluate(args.groups, args.models, args.workers)
    if args.report or "r14c" in args.models:
        for m in args.models:
            if m != "r14c":
                report(args.groups, m)
