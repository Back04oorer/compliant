"""Report end-to-end, first retry, eventual retry and per-attempt outcomes."""

import argparse
import json
from collections import Counter

import numpy as np

from . import bench
from .metrics import line
from .policy import OUT, load


def describe(rows):
    s = bench.summary(rows)
    missed = [
        r
        for r in rows
        if r["mode"] != "absent" and r["tests"] and not r["tests"][0]["held"]
    ]
    held_but_failed = [
        r
        for r in rows
        if r["mode"] != "absent"
        and not r["ok"]
        and any(event["held"] for event in r["recoveries"])
    ]
    s.update(
        retry_held_but_failed=len(held_but_failed),
        retry_recontact=sum(int(r["recontact"]) for r in held_but_failed),
        retry_recontact_seeds=[r["seed"] for r in held_but_failed if r["recontact"]],
        missed=len(missed),
        miss_open=sum(bool(r["recoveries"]) for r in missed),
        miss_first_held=sum(
            bool(r["recoveries"] and r["recoveries"][0]["held"]) for r in missed
        ),
        miss_recovered=sum(any(e["held"] for e in r["recoveries"]) for r in missed),
        miss_ok=sum(r["ok"] for r in missed if r["recoveries"]),
        retry_failure=dict(
            Counter(
                r["fault"] or ("recontact" if r["recontact"] else r["status"])
                for r in rows
                if r["mode"] != "absent" and r["recoveries"] and not r["ok"]
            )
        ),
        released_held=[r["seed"] for r in rows if r["gave_up"]],
        no_lock=sum(
            len(r["recoveries"]) > len(r["locks"])
            for r in rows
            if r["mode"] != "absent"
        ),
        limit_events=sum(max(r["guard"], r["torque"], r["speed"]) >= 1 for r in rows),
    )
    s["miss_recovered_rate"] = s["miss_recovered"] / len(missed) if missed else None
    s["miss_ok_rate"] = s["miss_ok"] / len(missed) if missed else None
    s["miss_open_ok_rate"] = s["miss_ok"] / s["miss_open"] if s["miss_open"] else None
    s["false_open_cases"] = s["retry_cases"] - s["miss_open"]
    return s


def paired(rows, other, model):
    pairs = list(zip(rows, other, strict=True))
    common = []
    rescued = regressed = 0
    for a, b in pairs:
        if (a["seed"], a["name"], a["mode"]) != (b["seed"], b["name"], b["mode"]):
            raise ValueError("unpaired jobs")
        if a["tests"][:1] != b["tests"][:1]:
            raise ValueError(("first attempt changed", a["seed"]))
        if a["mode"] == "absent":
            continue
        rescued += int(b["ok"] and not a["ok"])
        regressed += int(a["ok"] and not b["ok"])
        if not a["recoveries"] and (a["ok"], a["status"]) != (b["ok"], b["status"]):
            raise ValueError(("non-retry result changed", a["seed"]))
        if all(
            r["ok"] and r["recoveries"] and r["recoveries"][0]["motion"] for r in (a, b)
        ):
            common.append([r["recoveries"][0]["motion"] for r in (a, b)])
    metrics = {"n": len(common)}
    if common:
        for m, group in zip(("r15c", model), zip(*common), strict=True):
            metrics[m] = {}
            for key in group[0]:
                v = [e[key] for e in group if e[key] is not None]
                if v:
                    metrics[m][key] = {
                        "mean": float(np.mean(v)),
                        "p95": float(np.percentile(v, 95)),
                    }
    return {
        "rescued": rescued,
        "regressed": regressed,
        "r15c": describe(rows),
        model: describe(other),
        "paired_first_recovery": metrics,
    }


def write(key, obj):
    (OUT / f"{key}.json").write_text(
        json.dumps(obj, indent=1, default=lambda o: o.tolist(), allow_nan=False)
    )


def evaluate(groups, model, workers, report=False, reuse=False):
    data = {}
    with bench.pool(workers) as ex:
        for group in groups:
            jobs = bench.suite(group)
            x, p, bz = bench.actions(jobs)
            sides = []
            for m in ("r15c", model):
                key = f"{group}_{m}"
                if report or (reuse and m == "r15c" and (OUT / f"{key}.json").exists()):
                    rows = json.loads((OUT / f"{key}.json").read_text())
                    if [r["seed"] for r in rows] != [j[0] for j in jobs]:
                        raise ValueError("different regression suite")
                else:
                    rows = bench.batch(
                        ex,
                        jobs,
                        p,
                        bz,
                        None if m == "r15c" else x @ load(OUT / f"{m}.npz"),
                    )
                    write(key, rows)
                s = describe(rows)
                print(group, m, line(s), flush=True)
                print(
                    group,
                    m,
                    *[
                        s[k]
                        for k in (
                            "ok",
                            "n",
                            "missed",
                            "retry_cases",
                            "retry_attempts",
                            "first_retry_held",
                            "retry_held",
                            "retry_ok",
                            "recovery_seconds",
                            "recovery_peak",
                            "gave_up",
                            "no_lock",
                            "lost_swing",
                            "faults",
                            "guard",
                            "torque",
                        )
                    ],
                    flush=True,
                )
                sides.append(rows)
            data[group] = paired(*sides, model)
            for key in (
                "moved",
                "double",
                "absent",
                "shift",
                "blocked",
                "banana",
                "carrot",
                "lemon",
            ):
                subsets = [
                    [r for r in rows if key in (r["mode"], r["name"])] for rows in sides
                ]
                if subsets[0]:
                    data[group + "_" + key] = paired(*subsets, model)
            write(f"report_{model}", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", nargs="+")
    parser.add_argument("--model", default="r16")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--report", action="store_true")
    evaluate(**vars(parser.parse_args()))
