"""Pool rates over all cases but compare motion on common successes only."""

import json
from collections import Counter
from statistics import mean

from .bench import OUT


def summarize(rows, indices):
    present = [r for r in rows if r["mode"] != "absent"]
    retry = [r for r in present if r["retries"]]
    paired = [rows[i] for i in indices]
    return {
        "present": len(present),
        "ok": sum(r["ok"] for r in present),
        "empty_swing": sum(
            r["mode"] == "absent" and r["status"] == "swing" for r in rows
        ),
        "retry": len(retry),
        "retry_ok": sum(r["ok"] for r in retry),
        "recontact": sum(r["recontact"] for r in rows),
        "faults": Counter(r["fault"] for r in rows if r["fault"]),
        "limit_exceedances": sum(
            max(r["speed"], r["guard"], r["torque"]) >= 1 or r["margin"] <= 0
            for r in rows
        ),
        "maximum": {k: max(r[k] for r in rows) for k in ("speed", "guard", "torque")},
        "paired_mean": {
            k: mean(r[k] for r in paired)
            for k in (
                "step",
                "curvature",
                "jerk5",
                "tip_jerk",
                "path",
                "distance",
                "total",
                "work",
            )
            if paired and paired[0][k] is not None
        },
    }


def compare(group):
    data = json.loads((OUT / f"{group}.json").read_text())
    rows = data["base"], data["split"]
    ids = [[r["seed"] for r in rs] for rs in rows]
    assert ids[0] == ids[1] and len(ids[0]) == len(set(ids[0]))
    both = [
        i for i, (x, y) in enumerate(zip(*rows, strict=True)) if x["ok"] and y["ok"]
    ]
    return {
        "n": len(rows[0]),
        "paired_n": len(both),
        "100": summarize(rows[0], both),
        "200": summarize(rows[1], both),
    }


if __name__ == "__main__":
    report = {name: compare(name) for name in ("test", "shift", "jitter")}
    (OUT / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
