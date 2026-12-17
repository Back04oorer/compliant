"""Offline-only workspace scan. No edits to controller or deployed bounds."""

import json
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.produce_hz200 import audit, bench
from scripts.produce_smooth import bench as smooth
from scripts.produce_wrist.bounds import inside
from sim.piper_fast_grasp.produce_camera import calibration
from sim.piper_fast_grasp.produce_recovery import CENTER, HALF

OUT = Path("outputs/produce_reach21")
X = np.arange(-61, -10, 5) / 100
Y = np.arange(-315, 286, 50) / 1000


def prior(xy):
    return inside(np.asarray(xy), 0.0, CENTER, HALF)


def scan(xy, yaw, center=CENTER):
    return bool(np.isfinite(yaw) and -0.64 <= xy[0] <= -0.08 and -0.34 <= xy[1] <= 0.31)


def grid():
    rng = np.random.default_rng(3763)
    poses = []
    for i, j in product(range(len(X)), range(len(Y))):
        phase = rng.uniform(0, 60)
        for angle in range(6):
            for _ in range(3):
                poses.append([X[i], Y[j], np.deg2rad(-180 + phase + angle * 60)])
    return jobs(poses, 249000000, 11763)


def jobs(poses, start, seed):
    rng = np.random.default_rng(seed)
    assert start % 3 == 0
    return [
        (
            start + i,
            np.array(p),
            int(rng.integers(27)),
            float(rng.choice([0.0, 0.15, 0.32, 0.45])),
            True,
            float(rng.choice([0.0, 0.0, 0.045, 0.075])),
            "normal",
        )
        for i, p in enumerate(poses)
    ]


def init():
    global net, projection
    bench.init()
    net = audit.weights("selected")
    _, K, T, _ = calibration()
    projection = K @ np.linalg.inv(T)[:3]


def camera_margin(t, name):
    d = t.d
    pts = np.vstack(
        [
            v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            for g, v in t.vertices.items()
            if g in t.parts[name]
        ]
    )
    p = pts @ projection[:, :3].T + projection[:, 3]
    u, v = (p[:, :2] / p[:, 2:]).T
    return float(min(u.min(), v.min(), 639 - u.max(), 479 - v.max()))


def trial(arg):
    task, gate = arg
    _seed, p, start, dr, *_ = task[0]
    source = bench.base.run
    place = bench.physics.place
    result = {
        "x": float(p[0]),
        "y": float(p[1]),
        "yaw": float(p[2]),
        "start": start,
        "dr": dr,
        "old": prior(p[:2]),
    }

    def record(job):
        row = source(job)
        result["probe"] = any(r["held"] for r in row["tests"])
        result["first"] = bool(row["tests"] and row["tests"][0]["held"])
        return row

    def take(t, xy, yaw, q0, w0, name):
        z = place(t, xy, yaw, q0, w0, name)
        result["px"] = camera_margin(t, name)
        return z

    with (
        patch.object(bench.base, "run", record),
        patch.object(bench.physics, "place", take),
        patch.object(smooth.r10.u, "supported", gate),
    ):
        r = bench.run((task, net, "mix"))
    actor = smooth.actor
    q = actor.plant.traj[80 : actor.plant.k + 1, :7]
    result["reserve"] = np.minimum(
        q.min(0) - actor.limits[0], actor.limits[1] - q.max(0)
    ).tolist()
    result["end_phase"] = actor.history[-1][0]
    pts = np.asarray(actor.tip_actual)
    tags = np.repeat([row[0] for row in actor.history], 2)[: len(pts)]
    close = np.isin(tags, ["close", "probe"])
    low = close & (pts[:, 2] < 0.052)
    err = np.linalg.norm(pts[:, :2] - p[:2], axis=1)
    result["near"] = bool(np.any(low & (err < 0.035)))
    result["error"] = float(err[low].min(initial=1.0))
    result["angle"] = float(actor.angle)
    result["swing"] = bool(np.any(tags == "swing"))
    result["ok"] = bool(r["ok"] and not r["bridge_rejects"])
    for k in (
        "seed",
        "name",
        "profile",
        "lift",
        "distance",
        "rise",
        "fault",
        "status",
        "recontact",
        "hard",
        "margin",
        "retries",
        "speed",
        "torque",
        "guard",
        "bridge_rejects",
        "total",
        "jerk",
        "tipjerk",
        "work",
    ):
        result[k] = r[k]
    return result


def evaluate(tasks, gate, label, workers=9):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    packed = bench.base.base.b.prepare(tasks)
    OUT.mkdir(exist_ok=True, parents=True)
    with (
        ProcessPoolExecutor(
            workers, mp_context=mp.get_context("spawn"), initializer=init
        ) as ex,
        (OUT / f"{label}.partial").open("w") as f,
    ):
        for i, r in enumerate(ex.map(trial, ((t, gate) for t in packed), chunksize=2)):
            print(
                json.dumps(r, allow_nan=False, default=lambda x: x.tolist()),
                file=f,
                flush=True,
            )
            if i % 200 == 0:
                print(i, len(tasks), flush=True)
    (OUT / f"{label}.partial").replace(OUT / f"{label}.jsonl")


def read(label):
    return [json.loads(s) for s in (OUT / f"{label}.jsonl").read_text().splitlines()]


if __name__ == "__main__":
    evaluate(grid(), scan, "grid")
