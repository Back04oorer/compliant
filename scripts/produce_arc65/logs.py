"""Kinematic reconstruction from r6 feedback. The logs have no fruit trajectory."""

import json
import re
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from scripts.produce_speed_real.session import attempts
from sim.piper_fast_grasp.produce_once import Lock
from sim.piper_fast_grasp.produce_side import SPEED, Side
from sim.piper_fast_grasp.produce_vision import Track

OUT = Path("outputs/produce_arc65")
LOG = OUT / "r6.jsonl"


def summarize(rows, end):
    a = Side.trained()
    first = rows[0]
    name = first["fruit"]
    lock = Lock(
        name, Track(first["uid"], np.array(first["pose"]), 0.0, 2), first["mesh_dz"]
    )
    a.resume = np.array(first["q_in"]) if first["phase"] == "transfer" else None
    a.begin(lock, [*first["q_in"], first["width_in"]])
    errors = []
    xyz = []
    fb = [r["feedback"] for r in rows]
    for r, x in zip(rows, fb):
        phase, target, _ = a.next_target(
            SimpleNamespace(q=r["q_in"], qd=r["policy_qd"], width=r["width_in"])
        )
        assert phase == r["phase"]
        errors.append(max(abs(np.subtract(target, r["target"]))))
        a.d.qpos[a.pos] = x["q"]
        a.d.qpos[a.fingers] = [x["width"] / 2, -x["width"] / 2]
        mj.mj_forward(a.m, a.d)
        xyz.append(a.d.site_xpos[a.tip].copy())
    xyz = np.asarray(xyz)
    t = np.array([r["monotonic"] for r in rows])
    widths = np.array([r["width"] for r in fb])
    phases = np.array([r["phase"] for r in rows])
    clock = np.array([r["joint_stamp"] for r in fb])
    dt = np.diff(t) * 1000
    s = int(np.where(phases == "swing")[0][0])
    opening = next(
        i for i, r in enumerate(rows) if i >= s and r["jaw_request"] == 0.084
    )
    phases_ms = {}
    for key, group in groupby(range(len(rows)), key=lambda i: phases[i]):
        span = list(group)
        phases_ms[str(key)] = round(
            1000 * (t[min(len(rows) - 1, span[-1] + 1)] - t[span[0]])
        )
    pose, yaw = lock.track.xyza()
    inputs = np.array([r["qd_in"] for r in rows])
    predicted = Side.velocity_input(inputs[1:], inputs[:-1])
    replay_error = float(
        np.max(abs(predicted - np.array([r["policy_qd"] for r in rows[1:]])))
    )
    diagnostic = {
        "estimate_replay_error": replay_error,
        "last_accepted_qd_input": inputs[-1].tolist(),
        "last_accepted_qd_ack": fb[-1]["qd"],
        "last_accepted_gap_cmd_mm": round(rows[-1]["target"][-1] * 1000, 3),
    }
    match = re.search(r"估计 J(\d+) 速度 ([\d.]+) rad/s", end["reason"])
    if match and replay_error < 1e-6:
        # check_speed logs the absolute estimate to 3 decimals. Report both
        # possible signs as inferred values only. The rejected input is absent.
        axis = int(match[1]) - 1
        previous = inputs[-1, axis]
        candidates = []
        for estimate in [float(match[2]), -float(match[2])]:
            raw = estimate - np.clip(0.8 / 1.8 * (estimate - previous), -0.6, 0.6)
            if abs(raw) < SPEED[axis]:
                candidates.append(round(float(raw), 3))
        diagnostic["inferred_rejected_qd_not_measured"] = {
            "axis": axis + 1,
            "possible_rad_s": candidates,
        }
    return {
        **diagnostic,
        "uid": first["uid"],
        "reason": end["reason"],
        "n": len(rows),
        "phase_ms": phases_ms,
        "target_error": float(max(errors)),
        "pose": [*pose[:2], float(yaw)],
        "z": pose[2] + lock.dz,
        "min_gap_ms": float(min(dt)),
        "max_gap_ms": float(max(dt)),
        "p95_ms": float(np.percentile(dt, 95)),
        "mean_hz": 1000 / np.mean(dt),
        "same_joint_stamp": int((np.diff(clock) == 0).sum()),
        "approach_to_swing_ms": round((t[s] - t[0]) * 1000),
        "width_mm_at_close_swing_open_end": (
            1000 * widths[[np.where(phases == "close")[0][0], s, opening, -1]]
        )
        .round(2)
        .tolist(),
        "swing_ticks": len(rows) - s,
        "open_index": opening - s + 1,
        "time_low_ms": round((t[s] - t[np.where(xyz[:s, 2] < 0.04)[0][0]]) * 1000),
        "backswing_cm": round(100 * float(xyz[s:, 1].max() - xyz[s, 1]), 2),
        "tip_distance_to_open_cm": round(
            100
            * float(
                np.linalg.norm(np.diff(xyz[s : opening + 1], axis=0), axis=1).sum()
            ),
            2,
        ),
        "peak_raw_accepted": np.max(abs(np.array([r["qd"] for r in fb])), axis=0)
        .round(3)
        .tolist(),
        "peak_policy_accepted": np.max(
            abs(np.array([r["policy_qd"] for r in rows])), axis=0
        )
        .round(3)
        .tolist(),
    }


def main():
    data = [summarize(rows, end) for rows, end in attempts(LOG)]
    (OUT / "r6_analysis.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False)
    )
    for d in data:
        print(
            d["uid"],
            d["phase_ms"],
            d["time_low_ms"],
            d["width_mm_at_close_swing_open_end"],
            d["backswing_cm"],
            d["tip_distance_to_open_cm"],
            d["open_index"],
            round(d["mean_hz"], 1),
            round(d["p95_ms"], 1),
            d["same_joint_stamp"],
            d["target_error"],
        )


if __name__ == "__main__":
    main()
