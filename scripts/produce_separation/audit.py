"""Paired regression including all swings, retries, dropped items and limits."""

import argparse
from collections import Counter

import numpy as np

from . import bench
from .policy import OUT, load


def describe(rows):
    out = bench.stats(rows)
    flight = [r for r in rows if r["release_ms"] is not None]
    retry = [r for r in rows if r["mode"] != "absent" and r["recoveries"]]
    attempts = [e for r in retry for e in r["recoveries"]]
    complete = [r for r in rows if r["ok"]]
    out.update(
        status=dict(Counter(r["status"] for r in rows)),
        faults=dict(Counter(r["fault"] for r in rows if r["fault"])),
        retry_first=sum(r["recoveries"][0]["held"] for r in retry),
        retry_rate=out["retry_ok"] / len(retry) if retry else None,
        retry_attempts=len(attempts),
        retry_attempts_held=sum(e["held"] for e in attempts),
        retry_attempt_ok_rate=out["retry_ok"] / len(attempts) if attempts else None,
        false_open=sum(r["gave_up"] for r in rows),
        hidden_swing=sum(r["status"] == "swing" for r in rows if r["mode"] == "absent"),
        early_slip=sum(
            r["open_ms"] is not None and r["release_ms"] < r["open_ms"] for r in flight
        ),
        no_release=sum(
            r["status"] == "swing" and r["release_ms"] is None for r in rows
        ),
        short_gaps=sum(r["bounces"] for r in flight),
        any_retouch=sum(bool(r["recontact"] or r["bounces"]) for r in flight),
        far=sum(r["distance"] >= 0.60 for r in complete),
        low_arc=sum(r["arc"] for r in complete),
        recontact_ids=[r["seed"] for r in rows if r["recontact"]],
        max_impulse=max(r["impulse"] for r in rows),
        touch_failures=sum(r["recontact"] and r["distance"] < 0.2 for r in rows),
    )
    return out


def compare(a, b, name):
    if not a or len(a) != len(b):
        raise ValueError("need matched cases")
    common = []
    both = lost = rescued = new = saved = 0
    for x, y in zip(a, b, strict=True):
        if (x["seed"], x["name"], x["mode"]) != (y["seed"], y["name"], y["mode"]):
            raise ValueError("unmatched cases")
        if (
            x["tests"] != y["tests"]
            or x["recoveries"] != y["recoveries"]
            or x["locks"] != y["locks"]
        ):
            raise ValueError(("changed pickup", x["seed"]))
        if y.get("before") is None:
            if x["open_ms"] != y["open_ms"] or not np.array_equal(
                x["context"], y["context"]
            ):
                raise ValueError("first full-open request changed")
        elif x["context"] is not None and not np.array_equal(
            x["context"][:9], y["before"]
        ):
            raise ValueError("changed pre-swing context")
        rescued += int(x["recontact"] and y["ok"])
        saved += int(x["recontact"] and not y["recontact"])
        new += int(not x["recontact"] and y["recontact"])
        lost += int(x["ok"] and not y["ok"])
        both += int(x["ok"] and y["ok"])
        if x["ok"] and y["ok"]:
            common.append((x, y))
    out = {
        "r16d": describe(a),
        name: describe(b),
        "both_ok": both,
        "previously_ok_failed": lost,
        "cleared": saved,
        "new": new,
        "hit_to_ok": rescued,
    }
    if common:
        out["paired"] = {
            key: {
                metric: float(np.mean([r[metric] for r in rows]))
                for metric in (
                    "distance",
                    "rise",
                    "total",
                    "tip_jerk",
                    "launch",
                    "turn",
                    "drop",
                    "fraction",
                    "wrist",
                )
            }
            for key, rows in zip(("r16d", name), zip(*common), strict=True)
        }
    return out


def report(group, rows, other, model):
    output = {}
    for key, mask in [
        ("all", lambda r: True),
        ("retry", lambda r: bool(r["recoveries"]) and r["mode"] != "absent"),
        ("first", lambda r: not r["recoveries"]),
        ("absent", lambda r: r["mode"] == "absent"),
    ] + [
        (name, lambda r, n=name: r["name"] == n)
        for name in ("banana", "carrot", "lemon")
    ]:
        a = [r for r in rows if mask(r)]
        if a:
            output[key] = compare(a, [r for r in other if mask(r)], model)
    if group == "test":
        seeds = {r["seed"] for r in bench.read("r16d_impacts")}
        output["original18"] = compare(
            *[[r for r in side if r["seed"] in seeds] for side in (rows, other)], model
        )
        if output["original18"]["r16d"]["recontact"] != 18:
            raise ValueError("failed to reproduce original 18")
    return output


def evaluate(groups, model, workers, report_only):
    data = {}
    w = load(OUT / f"{model}.npz")
    with bench.pool(workers) as ex:
        for group in groups:
            inputs = bench.suite(group)
            rows = []
            for name, weights in (("r16d", None), (model, w)):
                key = f"{group}_{name}"
                if report_only or name == "r16d" and (OUT / f"{key}.json").exists():
                    results = bench.read(key)
                else:
                    results = bench.batch(ex, inputs, weights=weights)
                    bench.write(key, results)
                if [r["seed"] for r in results] != [j[0][0] for j in inputs]:
                    raise ValueError("seed order changed")
                rows.append(results)
                bench.report(key, results)
            data[group] = report(group, *rows, model)
            bench.write(f"report_{model}", data)
        random_groups = ("test", "holdout", "blind")
        if all(key in data for key in random_groups):
            merged = [
                [r for g in random_groups for r in bench.read(f"{g}_{policy}")]
                for policy in ("r16d", model)
            ]
            if len({r["seed"] for r in merged[0]}) != len(merged[0]):
                raise ValueError("duplicate random case")
            data["random_total"] = report("random_total", *merged, model)
            bench.write(f"report_{model}", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="+")
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--model", default="r17")
    p.add_argument("--report-only", action="store_true")
    evaluate(**vars(p.parse_args()))
