"""Optimize the handover from the follow-through to a fresh visual target."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .produce_continuous import fast
from .produce_relay import Feeder, Relay, direct, ppo


def init(path):
    global checkpoint
    checkpoint = path


def episode(seed, gate):
    t = Relay(seed, checkpoint)
    t.head["gate"] = gate
    sequence = [ppo.NAMES[seed % 3], ppo.NAMES[(seed + 1 + seed // 3 % 2) % 3]]
    feed = Feeder(sequence, 2)
    cost = 0.0
    prev = None
    first = None
    try:
        for _ in range(350):
            feed.update(t)
            t.step()
            if not first:
                first = t.last_release
            if not first or not first.transition:
                continue
            if first.status or t.monitor.recontact:
                return -12.0
            v = t.d.qvel[t.vel].copy()
            if prev is not None:
                cost += (
                    0.035 * np.sum((v - prev) ** 2)
                    + 0.08 * max(0.0, abs(v).max() - 3.4) ** 2
                )
            prev = v
            age = t.clock - first.transition
            if age <= 20:
                cost += 0.28 * max(0.0, 1.0 - np.linalg.norm(v))
            if t.phase == "descend":
                return 12.0 - 0.18 * age - cost
    except (RuntimeError, fast.SpeedLimit):
        pass
    finally:
        t.steps.close()
        t.observe = t.frame = None
    return -12.0


def pair(job):
    seed, a, b = job
    first = episode(seed, a)
    return first, first if np.array_equal(a, b) else episode(seed, b)


def train(args, pool):
    import torch

    torch.set_num_threads(1)
    data = direct.load(args.start)
    rng = np.random.default_rng(args.seed)
    gate = torch.nn.Parameter(
        torch.tensor(np.tile([-1.6, 2.0, 0.0, 0.0, 0.0, 0.0], (8, 1)))
    )
    opt = torch.optim.Adam([gate], lr=0.042)
    best = -np.inf
    for step in range(args.steps + 1):
        ref = gate.detach().clone()
        mu = ref.numpy()
        if step % 10 == 0:
            scores = list(pool.map(pair, [(825000 + i, mu, mu) for i in range(32)]))
            score = float(np.mean(scores))
            print(
                json.dumps(
                    {
                        "step": step,
                        "score": score,
                        "passed": int(sum(a > -12 for a, b in scores)),
                    }
                ),
                flush=True,
            )
            if score > best:
                best = score
                np.savez(args.out / "selected.npz", **data, gate=mu)
                (args.out / "selection.json").write_text(
                    json.dumps({"step": step, "score": score})
                )
        if step == args.steps:
            break
        std = 0.42 - 0.25 * step / args.steps
        noise = std * rng.standard_normal((args.batch, *mu.shape))
        samples = np.stack([mu + noise, mu - noise])
        scores = np.array(
            list(
                pool.map(
                    pair,
                    [
                        (args.seed + step * args.batch + i, a, b)
                        for i, (a, b) in enumerate(zip(*samples))
                    ],
                )
            )
        )
        advantage = torch.from_numpy(
            np.clip((scores - scores.mean(1, keepdims=True)).T, -2.0, 2.0)
        )
        for _ in range(4):
            shift = gate - ref
            ratio = torch.exp(
                ((torch.from_numpy(samples) - ref - 0.5 * shift) * shift).sum((2, 3))
                / std**2
            )
            loss = -torch.minimum(
                ratio * advantage, ratio.clamp(0.8, 1.2) * advantage
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=820000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--steps", type=int, default=150)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str))
    with ProcessPoolExecutor(
        args.batch,
        mp_context=mp.get_context("fork"),
        initializer=init,
        initargs=(args.start,),
    ) as pool:
        train(args, pool)
