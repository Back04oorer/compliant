"""Compare matched current-frame results. Keep repeated stress frames separate."""

import json
import sys
from collections import Counter, defaultdict

import numpy as np


def summarize(path):
    clips = defaultdict(list)
    totals = Counter()
    times = []
    with open(path) as stream:
        for line in stream:
            row = json.loads(line)
            clips[row["path"], row["target"], row["side"]].append(row)
    for (_, name, _), rows in clips.items():
        for fruit in [name] if name else ["banana", "carrot", "lemon"]:

            def mode(r, fruit=fruit):
                s = r["labels"].get(fruit, "")
                return next(
                    (
                        k
                        for k in [
                            "PARTIAL",
                            "OCCLUDED",
                            "FP 3D",
                            "FP 2D TABLE",
                            "FP 2D",
                            "RGB-D",
                        ]
                        if k in s
                    ),
                    "absent",
                )

            if not any(mode(r) != "absent" for r in rows):
                continue
            prev = None
            for r in rows:
                m = mode(r)
                group = (
                    "natural"
                    if not name
                    else "covered"
                    if r["covered"]
                    else "uncovered"
                )
                totals[group + " " + m] += 1
                if group == "covered":
                    totals["covered poses"] += int(fruit in r["pose"])
                    totals["covered locks"] += int(bool(r["lock"]))
                    totals["covered target locks"] += int(r["lock"] == fruit)
                    totals["covered displayed"] += int(
                        any(v[2].startswith(name + "-") for v in r["marks"])
                    )
                    if r["covered"] == 1:
                        totals["fully covered"] += 1
                if {m, prev} == {"FP 2D", "FP 3D"}:
                    totals[group + " switches"] += 1
                prev = m
            if name:
                after = [r for r in rows if r["i"] >= 19]
                totals["series"] += 1
                totals["same ID after"] += int(
                    all(
                        r["ids"][name] == rows[0]["ids"][name] and mode(r) != "absent"
                        for r in after
                    )
                )
                totals["lock before 3"] += sum(bool(r["lock"]) for r in after[:2])
                totals["first clear 3D"] += int(mode(after[0]) == "FP 3D")
                totals["lock recovered"] += int(any(r["lock"] for r in after))
        times.extend(r["ms"] for r in rows if r["i"] and not r["covered"])
    print(path, dict(totals), "p50 p95 ms", np.round(np.percentile(times, [50, 95]), 1))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        summarize(p)
