import sys
from collections import Counter

import numpy as np

from .bench import base, pool, run
from .policy import AXES, SHAPE
from .records import OUT, write


def weights(name):
    if name == "selected":
        with np.load(OUT / "selected.npz") as ck:
            if not (
                int(ck["hz"]) == 200
                and int(ck["reference_hz"]) == 100
                and ck["w"].shape == SHAPE
                and np.isfinite(ck["w"]).all()
                and np.array_equal(ck["axis_group"], AXES)
                and np.array_equal(ck["predictor"], np.load(OUT / "predict.npy"))
            ):
                raise ValueError("checkpoint and simulation disagree")
            return float(ck["gain"]), ck["w"]
    if name.startswith("lead"):
        gain = float(name[4:]) / 100
        return gain, np.load(OUT / "r20.npz")["w"]
    if name.startswith("r20b"):
        ck = np.load(OUT / f"{name}.npz")
        return float(ck["gain"]), ck["w"]
    if name in ("100", "split"):
        return name
    if name == "zero":
        return np.zeros(SHAPE)
    return np.load(OUT / f"{name}.npz")["w"]


def summary(rows):
    good = [r for r in rows if r["ok"]]
    ret = [r for r in rows if r["retries"] and r["mode"] != "absent"]
    stats = {
        k: float(np.mean([r[k] for r in good])) if good else 0
        for k in ("total", "distance", "jerk", "tipjerk", "work", "curvature")
    }
    return dict(
        n=len(rows),
        ok=len(good),
        contact=sum(r["recontact"] for r in rows),
        hard=sum(r["hard"] for r in rows),
        retry=len(ret),
        retry_ok=sum(r["ok"] for r in ret),
        faults=Counter(r["fault"] for r in rows if r["fault"]),
        absent_swing=sum(
            r["mode"] == "absent" and r["status"] == "swing" for r in rows
        ),
        **{
            k: max(r[k] for r in rows) for k in ("guard", "speed", "torque", "jaw_step")
        },
        **stats,
    )


def evaluate(ex, tasks, net, profile="mix"):
    return list(ex.map(run, ((t, net, profile) for t in tasks), chunksize=1))


def audit(group, names):
    if group == "dev":
        tasks = base.cases(95, 920, 205000000, 0.15) + base.shifted(272, 207000000)[:17]
    elif group == "normal":
        tasks = base.cases(600, 21351, 214500000, 0.15)
    elif group == "fresh":
        tasks = base.cases(480, 114679, 231000000, 0.15)
    elif group == "blind":
        tasks = base.cases(360, 733613, 225500000, 0.15)
    elif group == "shift":
        tasks = base.shifted(7112, 216500000, 2)
    elif group == "all":
        for grp in ("shift", "blind"):
            audit(grp, names)
        return
    elif group == "paced":
        tasks = base.cases(240, 301, 218500000, 0.12)
    else:
        raise ValueError(group)
    with pool() as ex:
        for name in names:
            rows = evaluate(
                ex, tasks, weights(name), group if group == "paced" else "mix"
            )
            write(f"{group}_{name}", rows)
            print(group, name, summary(rows), flush=True)


if __name__ == "__main__":
    audit(sys.argv[1], sys.argv[2:])
