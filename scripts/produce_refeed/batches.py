"""Test multiple visible bodies in one persistent MuJoCo scene, with no teleports."""

import json
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from time import monotonic

import numpy as np

from sim.piper_fast_grasp.produce_refeed_check import (
    NAMES,
    SCENE,
    LiveRefeed,
    PickLoop,
    RefeedBench,
)

from .diagnose import OUT


def group(job):
    count, seed = job
    rng = np.random.default_rng(seed)
    actor = LiveRefeed.trained()
    sim = RefeedBench(actor.limits)
    sim.strict = False
    loop = PickLoop()
    if count == 3:
        poses = {
            n: np.array(p) + rng.uniform(-1, 1, 3) * [0.067, 0.003, 0.032]
            for n, p in SCENE.items()
        }
    else:
        names = rng.permutation(NAMES)[:2]
        poses = {
            n: [
                rng.uniform(-0.45, -0.30),
                y,
                rng.uniform(-0.32, 0.32) + rng.integers(2) * np.pi,
            ]
            for n, y in zip(
                names, [rng.uniform(-0.158, -0.082), rng.uniform(0.06, 0.125)]
            )
        }
    row = {
        "seed": seed,
        "poses": {str(n): list(p) for n, p in poses.items()},
        "picked": [],
        "retry": 0,
        "miss": 0,
        "peak": 0.0,
        "status": "",
    }
    sim.setup(poses)
    try:
        for i in range(2 * count + 1):
            sim.see(loop)
            choice = loop.take(i == 0, monotonic())
            if not choice:
                row["status"] = loop.status
                break
            lock, retry = choice
            row["retry"] += int(retry)
            report, _ = sim.run_pick(actor, loop, choice)
            row["peak"] = max(sim.ratio, row["peak"])
            if report["outcome"] == "miss":
                row["miss"] += 1
            else:
                row["picked"].append(lock.name)
    except (ValueError, RuntimeError) as exc:
        row["status"] = str(exc)
    return row


if __name__ == "__main__":
    with ProcessPoolExecutor(9, mp_context=mp.get_context("spawn")) as pool:
        for n in [2, 3]:
            rows = list(pool.map(group, [(n, 8200 + j) for j in range(60)]))
            (OUT / f"loop_{n}.json").write_text(json.dumps(rows, ensure_ascii=False))
            print(n, Counter((r["status"], len(r["picked"])) for r in rows), flush=True)
