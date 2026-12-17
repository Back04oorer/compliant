"""Frozen head versus the actual r21 middle gate at matching seeds and clocks."""

import sys
from collections import Counter
from hashlib import sha256

import numpy as np

from . import bench as b
from .measure import OUT, dump


def cases(final=False):
    if final:
        return b.prepare(b.sample(720, 68362, 281100000))
    return b.prepare(b.sample(720, 65911, 279000000))


def assess(rows):
    return {
        "n": len(rows),
        "ok": sum(r["ok"] for r in rows),
        "faults": Counter(r["fault"] for r in rows if r["fault"]),
        "hard": [r["seed"] for r in rows if r["hard"]],
        "jaw": sum(bool(r["bridge_rejects"]) for r in rows),
        "touch": sum(r["recontact"] for r in rows),
        "retry": sum(r["retries"] > 0 for r in rows),
        "retry_ok": sum(r["ok"] and r["retries"] > 0 for r in rows),
        "peaks": [max(r[k] for r in rows) for k in ("speed", "guard", "torque")],
    }


def compare(a, c):
    assert len(a) == len(c) and all(
        r["seed"] == s["seed"] and r["profile"] == s["profile"] for r, s in zip(a, c)
    )
    ok = [i for i in range(len(a)) if a[i]["ok"] and c[i]["ok"]]
    result = {
        "n": len(ok),
        "before": assess(a),
        "after": assess(c),
        "gained": [s["seed"] for r, s in zip(a, c) if s["ok"] and not r["ok"]],
        "lost": [r["seed"] for r, s in zip(a, c) if r["ok"] and not s["ok"]],
    }
    for k in ("total", "distance", "rise", "jerk", "tipjerk", "work"):
        result[k] = [np.mean([rows[i][k] for i in ok]) for rows in (a, c)]
    for k in (
        "brake",
        "accel",
        "jerk",
        "joint_jerk",
        "time_turn",
        "turn",
        "dip",
        "slow",
        "coast",
        "back",
        "height",
        "length",
        "end",
        "endq",
    ):
        result["post_" + k] = [
            np.mean([rows[i]["post"][k] for i in ok]) for rows in (a, c)
        ]
    result["halt"] = [sum(rows[i]["post"]["dip"] < 0.10 for i in ok) for rows in (a, c)]
    result["turn_gain"] = sum(c[i]["post"]["dip"] > a[i]["post"]["dip"] for i in ok)
    result["end_shift_m"] = np.percentile(
        [
            np.linalg.norm(np.array(a[i]["post"]["final"]) - c[i]["post"]["final"])
            for i in ok
        ],
        [50, 95, 100],
    )
    return result


def selected(final=False):
    with np.load(OUT / ("selected.npz" if final else "coast.npz")) as cp:
        w = cp["w"]
        print("epoch", int(cp["epoch"]), flush=True)
    return w


def validate(tasks, w, prefix, model, workers=11):
    out = []
    for name, head in [("r21", None), ("r22", w)]:
        with b.pool(workers, "holdout") as ex:
            rows = b.batch(ex, tasks, head)
        out.append(rows)
        print(name, b.stats(rows), assess(rows), flush=True)
        dump(prefix + name + ".json", rows)
    results = {"all": compare(*out), "sha256": sha256(model.read_bytes()).hexdigest()}
    for name, fn in [
        ("recorded", lambda r: r["profile"] == "recorded"),
        ("other", lambda r: r["profile"] != "recorded"),
        ("middle", lambda r: r["y"] > 0.135),
        ("original", lambda r: r["y"] <= 0.135),
    ]:
        results[name] = compare(*[[r for r in rows if fn(r)] for rows in out])
    dump(prefix + "metrics.json", results)


if __name__ == "__main__":
    final = sys.argv[1:] == ["--final"]
    prefix = "final_" if final else ""
    tasks = cases(final)
    w = selected(final)
    model = OUT / ("selected.npz" if final else "coast.npz")
    validate(tasks, w, prefix, model)
