"""Paired x-slices with identical r7 clocks and held arm states at every x."""

import json
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.produce_arc65.evaluate import arc, flight
from scripts.produce_refeed.diagnose import LOG, attempts
from scripts.produce_side.bench import Bench
from sim.piper_fast_grasp.produce_camera import calibration
from sim.piper_fast_grasp.produce_layout import CENTER, HALF
from sim.piper_fast_grasp.produce_refeed import Refeed
from sim.piper_fast_grasp.produce_side import NAMES

OUT = Path("outputs/produce_recovery")


def snapshots():
    starts = []
    for rows, _ in attempts(LOG):
        r = rows[0]
        ts = np.array([row["monotonic"] for row in rows])
        dt = np.maximum(1, np.diff(np.rint((ts - ts[0]) * 1000).astype(int)))
        starts.append(
            (np.array(r["q_in"]), r["width_in"], dt, r["phase"] == "transfer")
        )
    return starts


def init():
    global b, starts
    b = Bench()
    b.a = Refeed.trained()
    starts = snapshots()


def case(job):
    x, n, i, dr = job
    seed = 6240000 + i * 3 + NAMES.index(n)
    q, w, dt, transfer = starts[(seed + 7) % len(starts)]
    rng = np.random.default_rng(seed)
    y = [-0.165, 0.135, -0.165, 0.135][i] if i < 4 else rng.uniform(-0.165, 0.135)
    angle = (0.40 if i < 2 else -0.40) if i < 4 else rng.uniform(-0.40, 0.40)
    yaw = angle + (i % 2) * np.pi
    a = b.a
    a.effort = 0.0

    def sense(t, phase, row):
        a.effort = float(t.d.actuator_force[7])

    r = b.run(
        n,
        seed,
        dr,
        pose=[x, y, yaw],
        initial=(q, w),
        from_hold=transfer,
        capture=sense,
        intervals=dt if not dr else None,
        measure=True,
    )
    return {
        "x": x,
        "y": y,
        "yaw": yaw,
        "item": n,
        "i": i,
        "dr": dr,
        "flight": bool(flight(r)),
        "arc": bool(arc(r)),
        "pick": bool(r["lift"] >= 0.07),
        "fail": r["hit"] or a.timing.get("why", ""),
        "margin": min(r["clearance"]),
        "angle_axis": int(np.argmin(r["clearance"])) + 1,
        "ratio": r["ratio"],
        "est": r.get("estimated_peak"),
        "distance": r["distance"],
    }


def camera():
    _, K, T, _ = calibration()

    def project(x, y, z):
        p = K @ np.linalg.solve(T, np.array([x, y, z, 1.0]))[:3]
        return (p[:2] / p[2]).round(1).tolist()

    for x in [-0.57, -0.56, -0.52, -0.47, -0.27, -0.26, -0.22, -0.17]:
        print("cam", x, *[project(x, y, 0.025) for y in [-0.165, 0.135]], flush=True)
    print("crop", CENTER - HALF, CENTER + HALF, flush=True)
    poses = [np.asarray(rows[0]["pose"])[:2, 3] for rows, _ in attempts(LOG)]
    print("recorded", np.percentile(poses, [0, 50, 100], axis=0), flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    camera()
    xs = range(-57, -16, 2)
    with ProcessPoolExecutor(
        14, mp_context=mp.get_context("spawn"), initializer=init
    ) as pool:
        for dr in [0.0, 1.0]:
            jobs = [(x / 100, n, i, dr) for x in xs for n in NAMES for i in range(10)]
            data = list(pool.map(case, jobs, chunksize=3))
            (OUT / f"slices_{int(dr)}.json").write_text(
                json.dumps(data, ensure_ascii=False)
            )
            for x in xs:
                rows = [r for r in data if r["x"] == x / 100]
                print(
                    dr,
                    x,
                    *[sum(r[k] for r in rows) for k in ("pick", "flight", "arc")],
                    Counter(r["fail"] for r in rows if r["fail"]),
                    round(min(r["margin"] for r in rows), 3),
                    round(max(r["ratio"] for r in rows), 3),
                    flush=True,
                )


if __name__ == "__main__":
    main()
