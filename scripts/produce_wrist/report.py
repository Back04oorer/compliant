"""Compare the paired RGB-D trials and the separate 5 by 5 pose grid."""

import json
from collections import Counter

import numpy as np

from scripts.produce_probe.refill import OUT as PREVIOUS
from scripts.produce_probe.refill_report import summary

from .policy import OUT

GROUPS = {
    "r10": (PREVIOUS, ["feed", "repeat"]),
    "r10_expanded": (OUT, ["control", "control2"]),
    "wrist": (OUT, ["first", "second"]),
    "fine": (OUT, ["final", "final2"]),
    "margin": (OUT, ["edge", "edge2"]),
    "wrist_new": (OUT, ["check"]),
    "fine_new": (OUT, ["blind"]),
    "margin_new": (OUT, ["edgecheck"]),
}


def series(group):
    root, labels = GROUPS[group]
    rows = []
    for tag in labels:
        rows += json.loads((root / f"{tag}_free_noisy.json").read_text())
    return rows


def counts(rows):
    return {
        "n": len(rows),
        "lift": sum((r.get("lift") or 0) >= 0.07 for r in rows),
        "success": sum(bool(r.get("success")) for r in rows),
    }


def scores(rows):
    result = summary(rows)
    result["lift"] = counts(rows)["lift"]
    result["center_within_3cm_of_border"] = counts(
        [r for r in rows if 0 <= r.get("margin_mm", 1.0e6) <= 30]
    )
    result["yaw_60_to_90"] = counts(
        [r for r in rows if abs((r.get("yaw", 0) + 90) % 180 - 90) >= 60]
    )
    result["interruptions"] = dict(
        Counter(r["reason"] for r in rows if r["status"] == "stopped")
    )
    result["regrasp_trials"] = sum(r.get("retries", 0) > 0 for r in rows)
    result["regrasp_success"] = sum(
        bool(r.get("success")) and r.get("retries", 0) > 0 for r in rows
    )
    result["max_logged_speed_ratio"] = max(r.get("peak", 0.0) for r in rows)
    return result


def grid_summary(file):
    with np.load(OUT / file) as archive:
        a = dict(archive)
    grid = a["scores"].reshape(5, 5, 24, 3, -1)
    rates = grid[..., :3].sum((2, 3)).astype(int)
    return {
        "n": len(a["scores"]),
        "success": int(rates[:, :, 1].sum()),
        "lift": int(rates[:, :, 2].sum()),
        "by_position_success": rates[:, :, 1].tolist(),
        "by_position_lift": rates[:, :, 2].tolist(),
        "by_yaw_success": grid[:, :, :, :, 1].sum((0, 1, 3)).astype(int).tolist(),
        "status": dict(Counter(a["status"].tolist())),
        "peak_speed": float(a["speed"].max()),
        "min_joint_margin": float(a["reserve"].min()),
        "recontacts": int(a["scores"][:, 13].sum()),
    }


def main():
    primary = series("r10")
    assert len(primary) == 120
    test = series("wrist_new")
    assert len(test) == 90
    report = {
        "setup": "One prop at a time. Real FoundationPose on simulated RGB-D. Success requires >=7 cm held lift, completed swing and >20 cm travel toward -Y. No tray collision.",
        "grid_axes": "X in [-56,-26] cm, Y in [-16.5,13.5] cm. Step 7.5 cm. Yaw -180 to +165 by 15 degrees, three props. Grid poses with simulated noise, no FP.",
        "paired": {},
        "grid": {},
    }
    for group in GROUPS:
        rows = series(group)
        reference = test if group.endswith("_new") else primary
        assert len(rows) == len(reference)
        for x, y in zip(rows, reference):
            if any(
                x[k] != y[k] for k in ["seed", "initial", "velocity", "fruit", "wait_s"]
            ):
                raise ValueError(f"unpaired data in {group}")
        r = scores(rows)
        if group == "r10":
            del r["center_within_3cm_of_border"]
        report["paired"][group] = r
        print(
            group,
            r["success"],
            r["range_55_to_75_cm"],
            r["longest_success_run"],
            r["interruptions"],
        )
    for key, file in [
        ("wrist", "grid.npz"),
        ("fine", "fine_grid.npz"),
        ("margin", "margin_grid.npz"),
    ]:
        r = grid_summary(file)
        print(key, r["lift"], r["success"], r["status"])
        report["grid"][key] = r
    (OUT / "r11_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
