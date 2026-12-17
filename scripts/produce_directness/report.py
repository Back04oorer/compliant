"""Pool disjoint evaluation seeds. Keep all failures in rate denominators."""

import json
from collections import Counter

import numpy as np

from scripts.produce_retry.metrics import camera

from .policy import OUT

GROUPS = ("random", "edge", "low")


def load(name):
    return json.loads((OUT / f"{name}.json").read_text())


def summarize():
    pairs = ("r18", "r19b")
    trials = [
        [r for group in GROUPS for r in load(f"{group}_{tag}_rows")] for tag in pairs
    ]
    ids = [[r["seed"] for r in rows] for rows in trials]
    if ids[0] != ids[1] or len(set(ids[0])) != len(ids[0]):
        raise ValueError("expected unique matched rolls")
    common = [
        i
        for i, pair in enumerate(zip(*trials, strict=True))
        if all(r["ok"] for r in pair)
    ]
    report = {"n": len(ids[0]), "paired_success_n": len(common)}
    for tag, rows in zip(pairs, trials, strict=True):
        groups = [load(f"{name}_{tag}") for name in GROUPS]
        rates = {
            key: sum(g[key] for g in groups)
            for key in (
                "ok",
                "released",
                "recontact",
                "retry",
                "retry_ok",
                "retry_held",
                "first_held",
            )
        }
        paired = {
            key: float(np.mean([rows[i][key] for i in common]))
            for key in (
                "path",
                "extra",
                "joint",
                "upward",
                "pick",
                "variation",
                "rough",
                "tip_jerk",
                "distance",
                "back",
                "length",
                "total",
            )
        }
        shift = load(f"shift_{tag}")
        first = load(f"replay_{tag}")[0]
        report[tag] = {
            "counts": rates,
            "faults": Counter(r["fault"] for r in rows if r["fault"]),
            "maxima": {
                key: max(r[key] for r in rows) for key in ("guard", "speed", "torque")
            },
            "paired_means": paired,
            "shifted": {
                k: shift[k]
                for k in ("n", "ok", "retry", "retry_ok", "absent_swing", "retry_path")
            },
            "carrot": {
                k: first[k] for k in ("path", "extra", "joint", "pick", "upward", "ok")
            },
        }
    for mode in ("natural", "offset"):
        report["r19b"][mode] = camera(load(f"fp_r19b_{mode}_free_noisy"))
    return report


if __name__ == "__main__":
    (OUT / "results.json").write_text(
        json.dumps(summarize(), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
