"""Compare continuous policies with all requested items in the denominator."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from .produce_relay import Feeder, Relay, ppo, run
from .produce_relay_eval import summarize
from .produce_speed import BASE, SpeedRelay, fast


class RandomizedProps:
    """Test the same poses on perturbed plants without leaking parameters to PPO."""

    def reset(self, seed):
        if not hasattr(self, "profile"):
            rng = np.random.default_rng([seed, 817])
            m = self.m
            mass = rng.uniform(0.70, 1.30, 3)
            friction = rng.uniform(0.75, 1.25, 3)
            pads = rng.uniform(0.8, 1.2)
            for i, name in enumerate(ppo.NAMES):
                body = m.body(name).id
                m.body_mass[body] *= mass[i]
                m.body_inertia[body] *= mass[i]
                m.geom_friction[list(self.parts[name])] *= friction[i]
            for name in ("gripper_link1", "gripper_link2"):
                m.geom_friction[m.geom(name).id] *= pads
            self.profile = {
                "mass": mass.tolist(),
                "friction": friction.tolist(),
                "pads": pads,
            }
            mujoco.mj_setConst(m, self.d)
        super().reset(seed)


class RandomBase(RandomizedProps, Relay):
    pass


class RandomSpeed(RandomizedProps, SpeedRelay):
    pass


def session(job):
    path, seed, count, randomize = job
    if randomize:
        cls = RandomBase if path == BASE else RandomSpeed
    else:
        cls = Relay if path == BASE else SpeedRelay
    t = cls(seed, path)
    rows = []
    failure = None
    peaks = np.zeros(7)

    def measure(table):
        np.maximum(peaks, np.abs(table.speeds).max(axis=0), out=peaks)
        return True

    try:
        for item in run(t, Feeder(ppo.NAMES, count), measure):
            rows.append(asdict(item))
    except (RuntimeError, fast.SpeedLimit) as e:
        measure(t)
        failure = "speed" if isinstance(e, fast.SpeedLimit) else str(e)
    finally:
        t.steps.close()
        t.observe = t.frame = None
    return {
        "profile": getattr(t, "profile", None),
        "seed": seed,
        "requested": count,
        "peak": t.peak,
        "axis": peaks.tolist(),
        "clock": t.clock,
        "rows": rows,
        "failure": failure,
        "attenuated": getattr(t, "attenuated", 0),
    }


def evaluate(pool, path, seeds, count, randomize):
    rows = list(pool.map(session, [(path, s, count, randomize) for s in seeds]))
    stats = summarize(rows)
    total = sum(r["clock"] for r in rows)
    stats.update(
        axis=np.max([r["axis"] for r in rows], axis=0).round(5).tolist(),
        attenuated=sum(r["attenuated"] for r in rows),
        ticks=total,
        full=sum(r["failure"] is None for r in rows),
        high_per_min=round(stats["high"] * 6000 / total, 2),
    )
    return {"weights": str(path), "summary": stats, "runs": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sessions", type=int, default=96)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--seed", type=int, default=951000)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--randomize", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        for path in args.weights:
            result = evaluate(
                pool,
                path,
                range(args.seed, args.seed + args.sessions),
                args.count,
                args.randomize,
            )
            print(path, json.dumps(result["summary"]), flush=True)
            with (args.out / f"{path.parent.name}-{path.stem}.json").open("x") as f:
                json.dump(result, f, indent=2)
