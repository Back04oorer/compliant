"""Use only recorded monotonic timestamps, split at each new action 1."""

import json
import re
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np

OUT = Path("outputs/produce_hz200")
BAGS = {
    "r12": (
        "produce_flow/20261216_224538_cb8afcaa.mcap",
        "2aa0f8942dc8ec6880a1f1185e948f543368a912b9d932a8b25ef5f6ec2d388f",
    ),
    "r17d": (
        "produce_efficiency/real.mcap",
        "e2644a7bb50ae91ce1baa8c3eb9d820db6c60e60b4fe0770201ba286cb228059",
    ),
    "r18": (
        "produce_directness/r18-Q7G3Cx/runs/produce_speed_real/20261217_102158_9ecefe50/20261217_102158_9ecefe50_0.mcap",
        "f1b8f9287cc445bcfb3e0754e5fa7605e18bba47b5c95bbf21914f5b4cc3e55c",
    ),
}


def write(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda x: np.asarray(x).tolist(),
        )
        + "\n"
    )


def logs():
    for name, (file, pin) in BAGS.items():
        raw = (Path("outputs") / file).read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError(file)
        events = [json.loads(x) for x in re.findall(rb'\{"[^\x00]+?\}(?=\x00)', raw)]
        assert events[0]["control_hz"] == 100
        rows = []
        episode = 0
        for r in events:
            if r["event"] == "target_accepted":
                assert r["action_id"] == len(rows) + 1
                rows.append(r)
            if r["event"] != "mit_confirmed" or not rows:
                continue
            episode += 1

            def col(k, rows=rows):
                return np.asarray([a[k] for a in rows])

            def bridge(k, rows=rows):
                return np.asarray([a["feedback"][k] for a in rows])

            ack = col("monotonic")
            assert np.all(np.diff(ack) > 0)
            yield SimpleNamespace(
                name=name,
                episode=episode,
                fit=name == "r12" or (name == "r17d" and episode <= 14),
                ack=(ack - ack[0]) * 1000,
                sensor=(col("joint_sample") - ack[0]) * 1000,
                bridge=(bridge("joint_stamp") - ack[0]) * 1000,
                phase=col("phase"),
                q=col("q_in"),
                qd=col("qd_in"),
                jaw=col("width_in"),
                effort=col("grip_effort"),
                u=col("target"),
                qb=bridge("q"),
                wb=bridge("width"),
                fruit=rows[0]["fruit"],
                rows=rows,
            )
            rows = []
        assert not rows


def stats(data):
    def cat(fn):
        return np.concatenate([fn(a) for a in data])

    def pct(x):
        return np.percentile(x, [5, 50, 95, 99, 100], axis=0)

    dt = cat(lambda a: np.diff(a.ack))
    age = cat(lambda a: a.ack - a.sensor)
    offset = cat(lambda a: a.bridge - a.sensor)
    q = cat(lambda a: a.q)
    b = cat(lambda a: a.qb)
    u = cat(lambda a: a.u)
    jaw = cat(lambda a: a.jaw)
    err = abs(q - u[:, :7])

    # The latest *previously accepted* target at the joint sample's time.
    def aligned(a):
        j = np.searchsorted(a.ack, a.sensor, side="right") - 1
        return abs(a.q[j >= 0] - a.u[j[j >= 0], :7])

    matched = cat(aligned)
    return {
        "episodes": len(data),
        "samples": len(q),
        "hz": 1000 / dt.mean(),
        "ack_dt": pct(dt),
        "sensor_age_at_ack": pct(age),
        "bridge_age_at_ack": pct(age - offset),
        "bridge_minus_policy": pct(offset),
        "duplicate_joint_samples": int(
            sum((np.diff(a.sensor) == 0).sum() for a in data)
        ),
        "q_exact": int((q == b).all(1).sum()),
        "newer_bridge_gt1ms": int((offset > 1).sum()),
        "bridge_q_max_axis": pct(abs(q - b).max(1)),
        "bridge_width_abs_mm": pct(1000 * cat(lambda a: abs(a.jaw - a.wb))),
        "target_instant_mae": err.mean(0),
        "target_instant_p95": np.percentile(err, 95, 0),
        "target_aligned_mae": matched.mean(0),
        "target_aligned_p95": np.percentile(matched, 95, 0),
        "width_instant_abs_mm": pct(abs(jaw - u[:, 7]) * 1000),
        "by_phase": {
            stage: {
                "n": int(mask.sum()),
                "mae": err[mask].mean(),
                "p95": np.percentile(err[mask], 95),
            }
            for stage in np.unique(cat(lambda a: a.phase))
            if (mask := cat(lambda a, stage=stage: a.phase == stage)).any()
        },
    }


if __name__ == "__main__":
    data = list(logs())
    result = {name: stats([a for a in data if a.name == name]) for name in BAGS}
    result["today"] = stats([a for a in data if a.name != "r12"])
    result["all"] = stats(data)
    write("feedback", result)
    print(result["today"])
