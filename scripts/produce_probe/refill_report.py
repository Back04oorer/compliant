"""Summarise paired random drops, including timeouts and failed executions."""

import json
from collections import Counter

import numpy as np

from .refill import NAMES, OUT


def outcome(row):
    if row.get("success"):
        return "success"
    if row["status"] == "swing":
        return "insufficient_lift_or_range"
    if row["status"] != "timeout":
        return row["status"]
    hint = row["reason"]
    for label, key in [
        ("偏航", "yaw"),
        ("贴边", "edge"),
        ("中心超出范围", "center"),
        ("等待有效 FP 3D", "unconfirmed_3d"),
        ("新画面", "stale"),
    ]:
        if label in hint:
            return key
    return "other_timeout"


def summary(rows):
    # Boundaries between source files, new scenes and any unsuccessful trial
    # break a run, even if the following grasp starts from the previous hold.
    best = streak = 0
    last = None
    for r in rows:
        if r["n"] == 1 or r["scene"] != last:
            streak = 0
        last = r["scene"]
        streak = streak + 1 if r.get("success") else 0
        best = max(streak, best)
    started = [r for r in rows if r.get("uid")]
    held = [r for r in started if r["hold_after_throw"]]
    completed = [r for r in started if r.get("success")]

    def timing(key):
        vals = [r[key] for r in started if r.get(key) is not None]
        return np.round(np.percentile(vals, [50, 90]), 4).tolist() if vals else None

    return {
        "n": len(rows),
        "trials_with_correct_class_fp3d": sum(r.get("seen", False) for r in rows),
        "center_inside_at_lock_or_timeout": sum(r.get("inside", False) for r in rows),
        "start": len(started),
        "started_from_hold": len(held),
        "unknown_first_phase": sum("first_phase" not in r for r in held),
        "direct_transfer": sum(r.get("first_phase") == "transfer" for r in held),
        "success": len(completed),
        "range_55_to_75_cm": sum(0.55 <= r["distance"] <= 0.75 for r in completed),
        "longest_success_run": best,
        "outcomes": dict(Counter(outcome(r) for r in rows)),
        "by_fruit": {
            n: dict(Counter(outcome(r) for r in rows if r["fruit"] == n)) for n in NAMES
        },
        "start_p50_p90": {
            k: timing(k)
            for k in (
                "after_landing_s",
                "lock_s",
                "frame_age",
                "xy_error_mm",
                "yaw_error",
                "speed",
            )
        },
    }


def load_trials(prefix, condition, seed, count):
    rows = json.loads((OUT / f"{prefix}_{condition}.json").read_text())
    if [r["seed"] for r in rows] != list(range(seed, seed + count)):
        raise ValueError(f"Incomplete or unpaired series: {prefix}_{condition}")
    return rows


def main():
    result = {
        "scope": "MuJoCo only. One prop at a time. Rendered RGB-D, actual FoundationPose. New visual lock supplies G in the test harness only.",
        "protocol": "Two seconds from drop to lock. Timed-out props are removed. A controller stop starts a separate scene for the next trial.",
        "success": "swing, held lift >= 7 cm and travel along -Y > 20 cm to first table impact. No tray collision.",
        "causes": "Timeout classification uses the displayed blocker, not mutually exclusive physical causes.",
        "groups": {},
    }
    for mode in ("free", "loose", "aligned", "center"):
        name = mode + "_noisy"
        rows = load_trials("feed", name, 217830, 30) + load_trials(
            "repeat", name, 217860, 90
        )
        result["groups"][name] = summary(rows)
    for profile in ("clean", "noisy", "stress"):
        name = "soft_" + profile
        rows = load_trials("feed" if profile == "noisy" else "vision", name, 217830, 30)
        result["groups"][name] = summary(rows)
    original = load_trials("repeat", "center_noisy", 217860, 90)
    rerun = load_trials("verify", "center_noisy", 217860, 90)
    for a, b in zip(original, rerun):
        if any(a[k] != b[k] for k in ("fruit", "initial", "velocity", "wait_s")):
            raise ValueError("verification input mismatch")
    result["separate_center_rerun"] = {
        "stats": summary(rerun),
        "changed_outcomes": [
            [a["seed"], outcome(a), outcome(b)]
            for a, b in zip(original, rerun)
            if outcome(a) != outcome(b)
        ],
    }
    (OUT / "report.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    for k, g in result["groups"].items():
        print(
            k,
            g["n"],
            g["start"],
            g["success"],
            g["outcomes"],
            g["start_p50_p90"]["after_landing_s"],
        )


if __name__ == "__main__":
    main()
