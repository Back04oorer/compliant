"""PPO finetuning on repeated picks, including starts from the preceding follow-through."""

import argparse
import functools
import json
import multiprocessing as mp
import operator
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

from . import produce_flow_train as ft
from .produce_rhythm import BASELINE, Rhythm, direct, fast, ppo, sample


def init():
    global t
    t = Rhythm()


def terminal(row):
    if not row["release"] or row["status"] in (
        "speed",
        "joint_limit",
        "collision",
        "joint_target",
    ):
        return -8.0
    z = row["rise"]
    return float(
        18.0 * min(z / 0.135, 1.0)
        + 2.0 * (z >= 0.103)
        + 4.0 * min(row["vz"] / 1.65, 1.0)
        + 2.7 * min(row["pitch"] / 36.0, 1.0)
        + 4.0 * min(row["forward"], 0.47)
        - 2.2 * row["dip"]
        - 0.35 * row["end_speed"]
        - 1.2 * max(0.0, row["peak"] - 3.8)
        - 0.09 * abs(row["release"] - 49)
        + 5.0 * (row["status"] == "ok")
        - 14.0 * min(row["dist"], 0.23)
        - 4.0 * (row["status"] == "recontact")
    )


def rollout(job):
    seed, weights, train, count = job
    t.new_scene()
    rng = np.random.default_rng(seed)
    noise = np.random.default_rng(seed + 23456) if train else None
    rows, batches = [], []
    for i in range(count):
        name = ppo.NAMES[(seed + i) % 3]
        placement = sample(name, rng)
        try:
            t.pick(name, placement)
        except (RuntimeError, fast.SpeedLimit) as e:
            rows.append({"name": name, "status": str(e) or "speed", "peak": t.peak})
            t.new_scene()
            continue
        r = t.swing(weights, noise)
        rows.append(r)
        if train and t.batch:
            k = max(0, r["release"] - 1) if r["release"] else len(t.batch) - 1
            t.batch[k][3] += terminal(r)
            batches.append(
                np.stack(
                    [
                        np.concatenate((x, a, m, np.float32([rew])))
                        for x, a, m, rew in t.batch
                    ]
                )
            )
        if r["status"] in (
            "speed",
            "collision",
            "joint_limit",
            "joint_target",
            "no_release",
        ):
            t.new_scene()
    return rows, batches


def stats(rows):
    ok = [r for r in rows if r["status"] == "ok"]

    def med(key, factor=1.0):
        return round(float(np.median([r[key] for r in ok])) * factor, 3) if ok else 0.0

    return {
        "n": len(rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "high": sum(r["rise"] >= 0.10 for r in ok),
        "cm": med("rise", 100),
        "vz": med("vz"),
        "pitch": med("pitch"),
        "forward": med("forward"),
        "dip": med("dip"),
        "ticks": med("release"),
        "error_cm": med("dist", 100),
        "end": med("end_speed"),
        "peak": max(r["peak"] for r in rows),
    }


def train(args, pool):
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    actor = ft.network()
    actor.load_state_dict(
        {k: torch.from_numpy(v) for k, v in direct.load(args.start).items()}
    )
    actor.to(args.device)
    critic = ft.network(1).to(args.device)
    pi = torch.optim.Adam(actor.parameters(), lr=args.lr)
    vf = torch.optim.Adam(critic.parameters(), lr=0.001)
    start = monotonic()
    best = -np.inf
    with (args.out / "progress.jsonl").open("x") as log:
        (args.out / "config.json").write_text(
            json.dumps(vars(args), default=str, indent=2)
        )
        for i in range(args.steps + 1):
            model = ft.dt.weights(actor)
            valid = i % 25 == 0 or i == args.steps
            for test in [True, False] if valid else [False]:
                if i == args.steps and not test:
                    break
                seed = 710000 if test else args.seed + i * args.workers
                jobs = [
                    (seed + j, model, not test, 3 if test else 2)
                    for j in range(args.workers)
                ]
                runs, data = zip(*pool.map(rollout, jobs))
                rows = functools.reduce(operator.iadd, runs, [])
                result = stats(rows)
                if test:
                    score = sum(terminal(r) if r.get("release") else -8 for r in rows)
                    result.update(score=round(score, 2))
                    ft.dt.save(args.out / f"ppo_{i:04d}.npz", actor)
                    if score > best:
                        best = score
                        ft.dt.save(args.out / "selected.npz", actor)
                        (args.out / "selection.json").write_text(
                            json.dumps(dict(step=i, **result))
                        )
                else:
                    result.update(
                        ft.update(
                            actor,
                            critic,
                            pi,
                            vf,
                            functools.reduce(operator.iadd, data, []),
                            args.device,
                            args.gain,
                        )
                    )
                result.update(step=i, valid=test, time=round(monotonic() - start, 1))
                print(json.dumps(result), file=log, flush=True)
                if test or i % 20 == 0:
                    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=Path, default=BASELINE)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=680000)
    p.add_argument("--lr", type=float, default=1.8e-5)
    p.add_argument("--gain", type=float, default=28.0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(
        args.workers, mp_context=mp.get_context("fork"), initializer=init
    ) as pool:
        train(args, pool)
