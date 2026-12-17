"""Compare measured and simulated motion in seconds from the full-open request."""

import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.signal import savgol_filter

OUT = Path("outputs/produce_coast22")
MCAP = "43e98d0485a4bdd20e931cf8849cc6094154934f7dcd1c2fb147d92597b58569"
DT = 0.005


def dump(name, data):
    (OUT / name).write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            default=lambda x: np.asarray(x).tolist(),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def resample(t, p):
    # Identical 5 ms time base for every derivative, including paced clocks.
    assert len(t) == len(p)
    return np.stack(
        [np.interp(np.arange(120) * DT, t, col) for col in np.array(p).T], axis=1
    )


def motion(t, p, q):
    points = resample(t, p)
    joints = resample(t, q)
    v = savgol_filter(points, 11, 3, deriv=1, delta=DT, axis=0)
    a = savgol_filter(points, 11, 3, deriv=2, delta=DT, axis=0)
    j = savgol_filter(points, 11, 3, deriv=3, delta=DT, axis=0)
    dq = savgol_filter(joints, 11, 3, deriv=1, delta=DT, axis=0)
    speed = np.linalg.norm(v, axis=1)
    accel = np.linalg.norm(a, axis=1)
    jerk = np.linalg.norm(j, axis=1)
    lo = 32
    hi = 91
    turn = lo + np.argmin(points[lo:hi, 1])
    brake = np.maximum(0, -(v * a).sum(1) / np.maximum(speed, 0.025))
    # Compare the turn before the deliberate final rest or hold.
    return {
        "speed": speed[::4],
        "vy": v[::4, 1],
        "path": points[::4],
        "time_turn": turn * DT,
        "turn": speed[turn],
        "slow": DT * np.count_nonzero(speed[lo:hi] < 0.13),
        "dip": speed[lo:hi].min(),
        "end": speed[-5:].mean(),
        "endq": np.max(np.abs(dq[-5:])),
        "coast": points[16, 1] - points[turn, 1],
        "back": points[-1, 1] - points[turn, 1],
        "height": points[:, 2].max(),
        "brake": brake[18:hi].max(),
        "accel": accel[18:-3].max(),
        "jerk": np.sqrt(np.mean(jerk[18:-4] ** 2)),
        "turn_y": points[turn, 1],
        "endpos": points[-1],
        "length": DT * speed[16:].sum(),
    }


def chunks(raw):
    rows = []
    for m in re.finditer(rb'\{"[^\x00]+?\}(?=\x00)', raw):
        x = json.loads(m.group())
        if x["event"] == "topcam":
            assert x["variant"] == "produce_hz200_r20"
        elif x["event"] == "target_accepted":
            assert x["action_id"] == 1 + len(rows)
            rows.append(x)
        elif x["event"] == "mit_confirmed" and rows:
            yield rows, x
            rows = []


def extract(raw):
    from sim.piper_fast_grasp.produce_side import Side

    arm = Side()

    def tip(q):
        arm.d.qpos[arm.pos] = q
        mj.mj_forward(arm.m, arm.d)
        return arm.d.site_xpos[arm.tip].copy()

    data = []
    for i, (rows, hold) in enumerate(chunks(raw)):
        phase = [r for r in rows if r["r17_open_tick"] > 0]
        rec = {
            "episode": i + 1,
            "fruit": rows[0]["fruit"],
            "reason": hold["reason"],
            "count": len(rows),
            "opened": len(phase),
        }
        if len(phase) == 122:
            start = phase[0]["publish_started"]
            t = np.array([r["joint_sample"] for r in rows]) - start
            ids = np.where(t >= -0.045)[0]
            q = np.asarray([rows[k]["q_in"] for k in ids])
            pos = np.asarray([tip(u) for u in q])
            rec.update(
                motion(t[ids], pos, q),
                hold_at=hold["monotonic"] - start,
                hold_speed=max(abs(np.array(hold["feedback"]["qd"]))),
                peak_guard=max(r["r12_guard_peak"] for r in rows),
            )
        data.append(rec)
    return data


def summary(data):
    ok = [r for r in data if "speed" in r]
    print(len(data), len(ok), Counter(r["reason"] for r in data).most_common(5))
    if ok:
        for k in (
            "hold_at",
            "time_turn",
            "turn",
            "dip",
            "slow",
            "coast",
            "back",
            "brake",
            "hold_speed",
            "peak_guard",
            "speed",
        ):
            print(k, np.round(np.median([r[k] for r in ok], axis=0), 3))


def clockbank(raw, n=None):
    clocks = []
    for rows, _ in chunks(raw):
        if len(rows) < 128:
            continue
        times = np.array([r["monotonic"] for r in rows])
        sensor = np.array([r["joint_sample"] for r in rows])
        bridge = np.array([r["feedback"]["joint_stamp"] for r in rows])
        clocks.append(
            np.column_stack(
                [np.diff(times), (times - sensor)[:-1], (times - bridge)[:-1]]
            )
            * 1000
        )
        if n and len(clocks) >= n:
            break
    return clocks


if __name__ == "__main__":
    raw = (OUT / "r20.mcap").read_bytes()
    assert sha256(raw).hexdigest() == MCAP
    data = extract(raw)
    banks = clockbank(raw)
    np.savez(OUT / "train_clocks.npz", *banks[:10])
    np.savez(OUT / "holdout_clocks.npz", *banks[10:24])
    dump("measured.json", data)
    summary(data)
