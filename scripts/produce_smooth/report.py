"""Recompute matched statistics from raw rows. Keep every failure in the denominator."""

import json
from collections import Counter
from hashlib import sha256

import numpy as np

from .evaluate import compare, summary
from .policy import OUT, SPEED


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def paired(a, b):
    result = compare(a, b)
    result["r11b"] = summary(a)
    result["r12"] = summary(b)
    pairs = [(x, y) for x, y in zip(a, b) if x["ok"] and y["ok"]]
    if pairs:
        delta = np.array([y["total"] - x["total"] for x, y in pairs])
        result["paired_ms"] = {
            "mean": round(float(1000 * delta.mean()), 2),
            "median": round(float(1000 * np.median(delta)), 2),
        }
    return result


def main():
    groups = ["recorded", "random", "shake", "grid", "retry", "fresh", "holdout"]
    data = {
        model: {group: read(f"{group}_{model}") for group in groups}
        for model in ["r11b", "r12"]
    }
    info = {"weights": sha256((OUT / "r12.npz").read_bytes()).hexdigest()}
    for label, keys in [
        *((g, [g]) for g in groups),
        ("single", ["recorded", "random", "shake", "grid", "fresh", "holdout"]),
        ("all", groups),
    ]:
        series = [[r for g in keys for r in rows[g]] for rows in data.values()]
        info[label] = paired(*series)
    for k in ["r11b", "r12"]:
        totals = info["all"][k]
        totals["speed_ratio_by_axis"] = (
            np.asarray(totals["peak_by_axis"]) / SPEED
        ).tolist()
        rows = read(k + "_free_noisy")
        totals["refill"] = {
            "n": len(rows),
            "success": sum(bool(r.get("success")) for r in rows),
            "outcomes": dict(Counter(r["status"] for r in rows)),
            "scenes": len({r["scene"] for r in rows}),
            "peak": max(r.get("peak", 0) for r in rows),
        }
        totals["exceptions"] = [
            {"seed": r["seed"], "fault": r["fault"]}
            for g in groups
            for r in data[k][g]
            if r["fault"]
        ]
    info["shadow"] = {}
    for key in ("transition", "step_rms", "rough_rms"):
        rows = [r for r in read("shadow") if r["old"][key] is not None]
        info["shadow"][key] = {
            "n": len(rows),
            **{k: float(np.mean([r[k][key] for r in rows])) for k in ("old", "new")},
        }
    (OUT / "report.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False)
    )
    for key in groups + ["single", "all"]:
        d = info[key]
        print(
            key,
            d["r11b"]["ok"],
            d["r12"]["ok"],
            d["r12"]["n"],
            d["r12"]["failures"],
            d["paired_ms"],
        )


if __name__ == "__main__":
    main()
