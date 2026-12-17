"""Shadow only. Never synthesize the real sensor stream after a changed action."""

import hashlib
import json
import re
from itertools import groupby

import mujoco as mj
import numpy as np

from sim.piper_fast_grasp import produce_probe as u
from sim.piper_fast_grasp import produce_recovery as p

DIGEST = "5113b9f674444374d6c6d5e1eec77eb43da70b3851a5b7deadea9dcc484f8b6e"


def session():
    raw = (u.OUT / "r9.mcap").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("expected uncompressed 195804 r9 trial")
    # This particular rosbag contains only uncompressed CDR std_msgs/String JSON.
    rows = [json.loads(s) for s in re.findall(rb'\{"[^\x00]+?\}(?=\x00)', raw)]
    assert len(rows) == 1547
    targets = [
        r for r in rows if r["event"] == "target_accepted" and r["fruit"] == "banana"
    ]
    assert [r["action_id"] for r in targets] == list(range(1, 900))
    end = [r for r in rows if r["event"] == "mit_confirmed"][-1]
    return targets, end["reason"]


def state(a, rows, i):
    r = rows[i]
    a.d.qpos[a.pos] = r["q_in"]
    a.d.qvel[a.vel] = r["policy_qd"]
    a.d.qpos[a.fingers] = np.array([0.5, -0.5]) * r["width_in"]
    a.width = rows[i - 1]["target"][7]
    a.grip_history.clear()
    # The child's joint_stamp isn't recorded. Reject duplicate feedback stamps.
    samples = [
        next(group) for _, group in groupby(rows[: i + 1], lambda s: s["feedback_time"])
    ]
    a.grip_history.extend((s["width_in"], s["grip_effort"]) for s in samples[-6:])
    a.ticks = i + 1
    a.locked = (np.array(r["pose"])[:3, 3], 0.0)
    mj.mj_forward(a.m, a.d)


def inspect(weights):
    b, reason = session()
    a = u.Probe.trained()
    a.configure(None, p.Policy(p.load()), None)
    pressed = [
        i
        for i, r in enumerate(b)
        if r["decision"] == "press" and b[i - 1]["decision"] != "press"
    ]
    first = next(i for i, r in enumerate(b) if r["decision"] == "open")
    data = {
        "end": reason,
        "press_seconds": round(b[-1]["monotonic"] - b[pressed[1]]["monotonic"], 3),
        "r9": [],
        "shadow": [],
    }
    for i in (first, pressed[1] + 45, len(b) - 9):
        state(a, b, i)
        w, e = np.transpose(a.grip_history)
        old = a.decide("banana")
        permit = a.release_permitted("banana")
        a.grip_history.extend(zip(w, np.full(6, -3.0)))
        ablation = a.decide("banana")
        data["r9"].append(
            {
                "tick": i + 1,
                "z_mm": round(a.tip_z * 1000, 2),
                "width_mm": (w * 1000).round(3).tolist(),
                "effort": e.tolist(),
                "log": b[i]["decision"],
                "replay": p.LABELS[old],
                "load_only_neg3": p.LABELS[ablation],
                "preflight": bool(permit),
            }
        )
    for start, stop in zip(pressed, [first + 1, len(b)]):
        a.configure(None, p.Policy(weights), None)
        a.scan_start = start + 1
        for i in range(start, stop, 9):
            state(a, b, i)
            choice = a.choose("banana", u.CLOSING)
            if choice != p.PRESS:
                break
        data["shadow"].append(
            {
                "tick": i + 1,
                "choice": p.LABELS[choice],
                "preflight": bool(a.release_permitted("banana")),
                "width_mm": round(a.aperture * 1000, 3),
            }
        )
    return data


if __name__ == "__main__":
    with np.load(u.OUT / "policy.npz") as f:
        data = inspect(dict(f))
    print(data)
    (u.OUT / "shadow.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
