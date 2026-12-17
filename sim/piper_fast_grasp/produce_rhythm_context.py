"""PPO with temporally correlated exploration of the 8-action output layer."""

import argparse
import functools
import json
import multiprocessing as mp
import operator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import mujoco
import numpy as np

from .produce_rhythm import BASELINE, Rhythm, direct, fast, flow, ppo, sample
from .produce_rhythm_train import stats

# Gaussian actions in a low-rank factorization of group x clock x motor.
# The feedback MLP still observes all measured joints, velocities, tip and fingers.
N = 10
BASIS = np.exp(
    -0.5 * ((np.arange(flow.LIMIT)[:, None] - np.linspace(4, 85, N)) / 5.8) ** 2
)
BASIS /= np.maximum(BASIS.sum(axis=1, keepdims=True), 1.0)
SCALE = np.array([0.065, 0.11, 0.048, 0.080, 0.050, 0.11, 0.044, 0.13])


def init(start, velocity):
    global t, base, key
    key = "velocity" if velocity else "context"
    base = direct.load(start)
    t = Rhythm()


def reward(r):
    if r["status"] == "speed":
        return -9.0 - 6.0 * (r["peak"] - fast.MAX_SPEED)
    if not r["release"] or r["status"] in ("speed", "collision", "joint_limit"):
        return -9.0
    z = r["rise"]
    return float(
        23 * min(z / 0.119, 1.0)
        + 3.0 * (z >= 0.103)
        + 3.0 * min(r["vz"] / 1.62, 1.0)
        + 2.0 * min(1.0, z / 0.103)
        + 3.5 * min(r["pitch"] / 37.0, 1.0)
        + 6.0 * min(r["forward"], 0.45)
        - 5.0 * r["dip"]
        - 1.4 * r["end_speed"]
        - 3.0 * max(0.0, r["peak"] - 3.8)
        - 0.05 * abs(r["release"] - 49)
        + 9.0 * (r["status"] == "ok")
        - 56.0 * min(r["dist"], 0.23)
        - 15.0 * (r["status"] == "recontact")
        - 0.45 * r["cost"]
    )


def placement(name, rng):
    p = sample(name, rng)
    if key == "velocity":
        p[0] = rng.uniform(-0.480, -0.461)
        p[1] = rng.choice([rng.uniform(-0.165, -0.103), rng.uniform(0.075, 0.135)])
    return p


def params(theta):
    if theta.shape[-1] == 7:
        return theta[..., 0, :] * 0.55
    return (BASIS @ theta * SCALE).astype(np.float32)


def pair(job):
    seed, group, a, b, prev = job
    name = ("banana", "carrot", "carrot", "lemon")[group]
    rng = np.random.default_rng(seed)
    t.new_scene()
    if prev is not None:
        # Start some grasps at a real follow-through state from the current actor.
        before = ppo.NAMES[seed % 3]
        try:
            t.pick(before, sample(before, rng))
            r = t.swing({**base, key: prev})
            if r["status"] != "ok":
                t.new_scene()
        except (RuntimeError, fast.SpeedLimit):
            t.new_scene()
    p = placement(name, rng)
    if name == "carrot":
        p[2] = (p[2] + np.pi / 2) % np.pi - np.pi / 2 + (group - 1) * np.pi
    try:
        t.pick(name, p)
    except (RuntimeError, fast.SpeedLimit):
        return None
    fields = (t.d.qpos, t.d.qvel, t.d.ctrl, t.d.qacc_warmstart)
    saved = [f.copy() for f in fields]
    width, delay, peak = t.width, t.delayed, t.peak
    out = []
    for h in (a, b):
        mujoco.mj_resetData(t.m, t.d)
        for f, v in zip(fields, saved):
            f[:] = v
        mujoco.mj_forward(t.m, t.d)
        t.width, t.delayed, t.peak = width, delay, peak
        ctx = np.zeros((4, 7) if key == "velocity" else (4, flow.LIMIT, 8), np.float32)
        ctx[group] = params(h)
        r = t.swing({**base, key: ctx})
        out.append(reward(r))
    return out


def val(job):
    seed, ctx = job
    t.new_scene()
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(3):
        name = ppo.NAMES[(seed + i) % 3]
        try:
            t.pick(name, placement(name, rng))
            r = t.swing({**base, key: ctx})
            r["score"] = reward(r)
            if r["status"] in ("speed", "collision", "joint_limit", "no_release"):
                t.new_scene()
        except (fast.SpeedLimit, RuntimeError) as e:
            r = {
                "name": name,
                "status": str(e) or "speed",
                "peak": t.peak,
                "score": -10.0,
            }
            t.new_scene()
        rows.append(r)
    return rows


def train(args, pool):
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    data = direct.load(args.start)
    initial = (
        np.zeros((4, 1, 7)) if args.velocity else data.get("theta", np.zeros((4, N, 8)))
    )
    theta = torch.nn.Parameter(torch.tensor(initial))
    opt = torch.optim.Adam([theta], lr=args.lr)
    best = -np.inf
    begin = monotonic()
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    for step in range(args.steps + 1):
        mu = theta.detach().numpy().copy()
        ctx = params(mu)
        if step % 20 == 0 or step == args.steps:
            rows = functools.reduce(
                operator.iadd, pool.map(val, [(710000 + i, ctx) for i in range(16)]), []
            )
            score = sum(
                r["score"] + 4 * (r["status"] == "ok" and r["rise"] >= 0.1)
                for r in rows
            )
            result = dict(
                step=step,
                seconds=round(monotonic() - begin, 1),
                score=round(score, 1),
                **stats(rows),
            )
            print(json.dumps(result), flush=True)
            if args.velocity:
                data.update(velocity=ctx)
            else:
                data.update(context=ctx, theta=mu)
            np.savez(args.out / f"ppo_{step:04d}.npz", **data)
            if score > best:
                best = score
                np.savez(args.out / "selected.npz", **data)
                (args.out / "selection.json").write_text(json.dumps(result))
        if step == args.steps:
            break
        std = args.std * (1.0 - 0.63 * step / args.steps)
        groups = np.arange(args.batch) % 4
        old = mu[groups]
        noise = rng.standard_normal(old.shape)
        a, b = old + std * noise, old - std * noise
        jobs = [
            (
                args.seed + step * args.batch + i,
                g,
                a[i],
                b[i],
                ctx
                if (i % 8 == step % 8 or (args.velocity and (i + step) % 2 == 1))
                else None,
            )
            for i, g in enumerate(groups)
        ]
        rewards = list(pool.map(pair, jobs))
        delta = np.array([np.clip(r[0] - r[1], -9, 9) if r else 0 for r in rewards])
        adv = torch.tensor(np.stack([delta, -delta])) / max(0.5, delta.std())
        obs = torch.tensor(np.stack([a, b]))
        ref = torch.tensor(old)
        for _ in range(4):
            shift = theta[groups] - ref
            ratio = torch.exp(((obs - ref - 0.5 * shift) * shift).sum((2, 3)) / std**2)
            loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=Path, default=BASELINE)
    p.add_argument("--velocity", action="store_true")
    p.add_argument("--steps", type=int, default=360)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.012)
    p.add_argument("--std", type=float, default=0.22)
    p.add_argument("--seed", type=int, default=750000)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    with ProcessPoolExecutor(
        args.batch,
        mp_context=mp.get_context("fork"),
        initializer=init,
        initargs=(args.start, args.velocity),
    ) as pool:
        train(args, pool)
