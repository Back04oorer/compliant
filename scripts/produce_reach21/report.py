"""Build per-fruit reach cells and paired evaluation summaries from saved runs."""

import json
import math
from collections import defaultdict
from hashlib import sha256

import numpy as np

from . import survey as s
from .variant import region

FRUIT = ("banana", "carrot", "lemon")


def area(low, high):
    # On both boxes the 55 cm radial boundary is tighter than X = -56 cm.
    def primitive(y):
        return (y * math.sqrt(55**2 - y**2) + 55**2 * math.asin(y / 55)) / 2 - 26 * y

    return primitive(high) - primitive(low)


def stats(rows):
    return {
        "n": len(rows),
        "near": sum(r["near"] for r in rows),
        "lift": sum(r["lift"] >= 0.07 for r in rows),
        "success": sum(r["ok"] for r in rows),
        "full": sum(r["px"] >= 2 for r in rows),
        "success_full": sum(r["ok"] and r["px"] >= 2 for r in rows),
        "hard": sum(r["hard"] for r in rows),
        "jaw": sum(bool(r["bridge_rejects"]) for r in rows),
        "retry": sum(r["retries"] > 0 for r in rows),
        "retry_ok": sum(r["retries"] > 0 and r["ok"] for r in rows),
    }


def breakdown(rows):
    return {
        "all": stats(rows),
        **{f: stats([r for r in rows if r["name"] == f]) for f in FRUIT},
    }


def paired(before, after):
    b = {r["seed"]: r for r in before}
    a = {r["seed"]: r for r in after}
    assert len(a) == len(b) == len(before) == len(after) and a.keys() == b.keys()
    assert all(
        a[i][k] == b[i][k]
        for k in ("x", "y", "yaw", "name", "start", "dr", "profile")
        for i in a
    )
    return {
        "gained": sum(a[i]["ok"] and not b[i]["ok"] for i in a),
        "lost": sum(b[i]["ok"] and not a[i]["ok"] for i in a),
    }


def cells():
    groups = defaultdict(list)
    for label in ("grid", "grid21"):
        for r in s.read(label):
            groups[(label, r["x"], r["y"], r["name"])].append(r)
    with np.load(s.OUT / "static.npz") as data:
        np.testing.assert_array_equal(data["x"], s.X)
        np.testing.assert_array_equal(data["y"], s.Y)
        both = data["both"].sum(axis=2)
    points = []
    for i, x in enumerate(s.X):
        for j, y in enumerate(s.Y):
            inside = region((x, y), 0)
            cell = [int(both[i, j]), int(s.prior((x, y))), int(inside)]
            for f in FRUIT:
                a = groups["grid", x, y, f]
                b = groups["grid21", x, y, f]
                assert len(a) == 6 and len(b) == 6 * inside
                if inside:
                    paired(a, b)
                r, t = stats(a), stats(b)
                cell.append(
                    [
                        r[k]
                        for k in (
                            "near",
                            "lift",
                            "success",
                            "full",
                            "success_full",
                            "hard",
                        )
                    ]
                    + [t[k] for k in ("success", "success_full", "hard")]
                )
            points.append(cell)
    return points


def report():
    rows = {
        k: s.read(k)
        for k in (
            "plus",
            "minus",
            "original",
            "original_r20",
            "stress",
            "grid21",
            "extra_zero",
            "regression",
            "rim",
            "middle",
            "perimeter",
            "retained",
        )
    }
    rows["added"] = rows["plus"] + rows["minus"]
    rows["zero_plus"] = [r for r in rows["extra_zero"] if r["y"] > 0.135]
    rows["zero_minus"] = [r for r in rows["extra_zero"] if r["y"] < -0.165]
    result = {key: breakdown(v) for key, v in rows.items()}
    result["paired"] = {
        k: paired(rows[j], rows[k])
        for j, k in [
            ("original_r20", "original"),
            ("original_r20", "retained"),
            ("extra_zero", "added"),
            ("zero_plus", "plus"),
            ("zero_minus", "minus"),
        ]
    }
    result["cm2"] = [area(-16.5, 13.5), area(-21.5, 13.5), area(-21.5, 18.5)]
    result["cm2_middle"] = area(-16.5, 13.5) + 12 * 5
    result["rim_check"] = paired(rows["minus"], rows["rim"])
    for label in ("rim", "middle", "retained", "perimeter"):
        group = rows[label]
        result[label]["min_joint6_rad"] = min(r["reserve"][5] for r in group)
        result[label]["min_gap_mm"] = 1000 * min(r["rim_gap"] for r in group)
        result[label]["intersection"] = sum(r["rim_gap"] <= 0 for r in group)
        result[label]["full_clear_success"] = sum(
            r["ok"] and r["px"] >= 2 and r["rim_gap"] > 0 for r in group
        )
    return result


def incidents():
    return [
        [round(100 * r["x"], 2), round(100 * r["y"], 2), FRUIT.index(r["name"]), label]
        for label in ("grid21", "plus", "rim", "middle")
        for r in s.read(label)
        if r["hard"] or r.get("rim_gap", 1) <= 0
    ]


def candidate():
    with np.load(s.OUT / "selected.npz") as data:
        parent = str(data["parent"])
        assert sha256((s.bench.OUT / "selected.npz").read_bytes()).hexdigest() == parent
        assert int(data["hz"]) == 200
        return {
            "offline_only": True,
            "policy_head_sha256": sha256(
                (s.OUT / "selected.npz").read_bytes()
            ).hexdigest(),
            "parent_sha256": parent,
            "epoch": int(data["epoch"]),
            "selector": "scripts.produce_reach21.middle.middle",
            "original_box_m": [-0.56, -0.26, -0.165, 0.135],
            "original_radius_m": 0.55,
            "union_extension_m": [-0.48, -0.36, 0.135, 0.185],
            "clear_center": False,
            "sets": ["retained", "middle", "perimeter"],
        }


if __name__ == "__main__":
    output = report()
    (s.OUT / "candidate.json").write_text(json.dumps(candidate(), indent=2) + "\n")
    (s.OUT / "incidents.json").write_text(
        json.dumps(incidents(), separators=(",", ":")) + "\n"
    )
    (s.OUT / "cells.json").write_text(json.dumps(cells(), separators=(",", ":")) + "\n")
    (s.OUT / "summary.json").write_text(json.dumps(output, indent=2) + "\n")
    for label, group in output.items():
        print(label, group.get("all", group) if isinstance(group, dict) else group)
