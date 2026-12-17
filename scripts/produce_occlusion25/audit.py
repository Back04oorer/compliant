"""Audit accepted lock observations, grouping repeated motor ticks by capture stamp."""

import collections
import hashlib
import json
import math
import re
import tarfile
from pathlib import Path

OUT = Path("outputs/produce_occlusion25")


def events(raw):
    for m in re.finditer(rb'\{"[^\x00]+?\}(?=\x00)', raw):
        yield json.loads(m.group())


def summarize(rows):
    counts = collections.Counter()
    sessions = []
    seq = None
    for v in rows:
        name = v.get("event")
        counts[name] += 1
        if name == "mit_started":
            seq = None
        if name in ("target_accepted", "target") and v.get("fruit"):
            if seq is None or v.get("action_id") == 1:
                seq = {
                    "fruit": v["fruit"],
                    "locks": [],
                    "ticks": 0,
                    "reason": "",
                    "phases": {},
                }
                sessions.append(seq)
            seq["ticks"] += 1
            phase = v.get("phase")
            seq["phases"][phase] = seq["phases"].get(phase, 0) + 1
            q = v.get("pose")
            if not q or "pose_time" not in v:
                continue
            sample = {
                "t": v["pose_time"],
                "uid": v.get("uid"),
                "x": q[0][3] * 1000,
                "y": q[1][3] * 1000,
                "z": q[2][3] * 1000,
                "yaw": math.degrees(math.atan2(q[1][0], q[0][0])),
            }
            if seq["locks"]:
                old = seq["locks"][-1]
                if all(old[k] == sample[k] for k in sample):
                    continue
                sample.update(
                    dxy=math.hypot(sample["x"] - old["x"], sample["y"] - old["y"]),
                    turn=abs(math.remainder(sample["yaw"] - old["yaw"], 360)),
                    dt=sample["t"] - old["t"],
                )
            sample.update(
                phase=phase, attempt=v.get("attempt"), tick=v.get("action_id")
            )
            seq["locks"].append(sample)
        if name == "mit_confirmed" and seq is not None:
            seq["reason"] = v.get("reason", "")
            seq = None
    return {"counts": counts, "actions": sessions}


def main():
    all_logs = {}
    seen = {}
    with tarfile.open(OUT / "trials.tgz", "r|gz") as files:
        for f in files:
            raw = files.extractfile(f).read()
            digest = hashlib.sha256(raw).hexdigest()
            if digest in seen:
                all_logs[f.name] = {"duplicate": seen[digest]}
                continue
            seen[digest] = f.name
            data = (
                events(raw)
                if f.name.endswith(".mcap")
                else map(json.loads, raw.splitlines())
            )
            all_logs[f.name] = dict(sha256=digest, **summarize(data))
    (OUT / "audit.json").write_text(
        json.dumps(all_logs, ensure_ascii=False, indent=2) + "\n"
    )
    for name, r in all_logs.items():
        if "duplicate" in r:
            continue
        a = r["actions"]
        print(
            Path(name).name,
            sum(r["counts"].values()),
            len(a),
            sum(len(t["locks"]) for t in a),
        )
        if "r24-" in name:
            for i, t in enumerate(a, 1):
                print(
                    i,
                    t["fruit"],
                    t["ticks"],
                    t["reason"],
                    [
                        (
                            x["uid"],
                            x["phase"],
                            round(x.get("dxy", 0), 1),
                            round(x.get("turn", 0), 1),
                            round(x.get("dt", 0), 2),
                        )
                        for x in t["locks"]
                    ],
                )


if __name__ == "__main__":
    main()
