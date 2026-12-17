"""Matched seeds. Veto any rollout failing the simulated bridge gap check."""

import json

import numpy as np

from .records import OUT, write

NAMES = ("100", "split", "r20b")


def good(r):
    return bool(r["ok"] and not r["bridge_rejects"])


def tally(rows, ix):
    retry = [r for r in rows if r["mode"] != "absent" and r["retries"]]
    return {
        "n": len(rows),
        "present": sum(r["mode"] != "absent" for r in rows),
        "ok": sum(map(good, rows)),
        "raw": sum(r["ok"] for r in rows),
        "retry": len(retry),
        "retry_ok": sum(map(good, retry)),
        "empty_swing": sum(
            r["mode"] == "absent" and r["status"] == "swing" for r in rows
        ),
        "hard": [(r["seed"], r["fault"]) for r in rows if r["hard"]],
        "veto": sum(r["bridge_rejects"] > 0 for r in rows),
        "recontact": sum(r["recontact"] for r in rows),
        "maxima": {
            k: max(r[k] for r in rows) for k in ("guard", "speed", "torque", "jaw_step")
        },
        "paired": {
            k: np.mean([rows[i][k] for i in ix])
            for k in ("jerk", "tipjerk", "total", "distance", "curvature", "work")
        },
        "by_fruit": {
            name: sum(good(r) for r in rows if r["name"] == name)
            for name in ("banana", "carrot", "lemon")
        },
    }


def read(group, name):
    return json.loads((OUT / f"{group}_{name}.json").read_text())


def compare(groups, names=NAMES):
    sets = {key: [r for g in groups for r in read(g, key)] for key in names}
    seeds = [r["seed"] for r in sets["100"]]
    assert len(set(seeds)) == len(seeds)
    assert all([r["seed"] for r in rs] == seeds for rs in sets.values())
    ix = [
        i for i, z in enumerate(zip(*sets.values(), strict=True)) if all(map(good, z))
    ]
    result = {k: tally(rows, ix) for k, rows in sets.items()}
    return dict(paired_count=len(ix), **result)


if __name__ == "__main__":
    report = {group: compare([group]) for group in ("blind", "normal", "shift")}
    report["pooled"] = compare(["blind", "normal"])
    write("results", report)
    for group, data in report.items():
        print(group, data["paired_count"])
        for name in NAMES:
            r = data[name]
            print(
                name,
                r["ok"],
                r["retry_ok"],
                r["retry"],
                r["recontact"],
                r["hard"],
                r["veto"],
                *[round(x, 4) for x in r["paired"].values()],
            )
