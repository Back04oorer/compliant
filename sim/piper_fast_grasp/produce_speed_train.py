"""Paired PPO updates of posture-conditioned, time-correlated motor residuals."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from .produce_rhythm import Rhythm, direct, fast
from .produce_rhythm_context import N, params
from .produce_speed import BASE, OUT, SpeedEnvelope, posture


class Training(SpeedEnvelope, Rhythm):
    def trial(self, row, offset, weights=None):
        d = self.d
        mujoco.mj_resetData(self.m, d)
        self.group = int(row[1])
        self.target = ("banana", "carrot", "carrot", "lemon")[self.group]
        self.width, self.delayed = row[3:5]
        self.lock = (np.array([0.0, 0.0, row[5]]), 0.0)
        k = 6
        for a in (d.qpos, d.qvel, d.ctrl, d.qacc_warmstart):
            a[:] = row[k : k + a.size]
            k += a.size
        assert k == len(row)
        # Previous delivery is removed by inspection before this flight lands.
        for name in ("banana", "carrot", "lemon"):
            if name != self.target:
                self.remove(name)
        mujoco.mj_forward(self.m, d)
        self.peak = 0.0
        self.attenuated = 0
        policy = base if weights is None else weights
        ctx = policy["context"].copy()
        ctx[self.group] += offset
        r = self.swing({**policy, "context": ctx})
        z = r["rise"]
        if r["status"] == "speed":
            score = -30.0 - 10.0 * (self.peak - fast.MAX_SPEED)
        elif not r["release"]:
            score = -12.0 + 8.0 * min(r["lift"], 0.25)
        else:
            score = (
                12.0 * (r["status"] == "ok")
                + 5.0 * (z >= 0.101)
                + 10.0 * min(z / 0.115, 1.0)
                - 45.0 * min(0.22, r["dist"])
                - 5.0 * (r["status"] == "recontact")
                - 1.7 * r["dip"]
                - 0.035 * abs(r["release"] - 52)
            )
        score -= (
            6.0 * max(0.0, self.peak - 4.05) ** 2
            + 0.07 * self.attenuated
            + 0.24 * r["cost"]
        )
        return float(score), r["status"] == "ok" and z >= 0.10, self.peak


def init():
    global table, base, states
    base = direct.load(BASE)
    states = np.load(OUT / "states.npy")
    table = Training()


def pair(job):
    i, a, b = job
    return [table.trial(states[i], x)[0] for x in (a, b)]


def evaluate(job):
    i, offset = job
    return table.trial(states[i], offset)


def train(args, pool):
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    actor = direct.load(BASE)
    data = np.load(OUT / "states.npy")
    pos = Training().pos
    features = np.array([posture(s[6 + pos]) for s in data])
    groups = data[:, 1].astype(int)
    val = np.flatnonzero(data[:, 0] >= 970260)
    if not val.size:
        raise ValueError("Generate the full closure bank first")
    bins = [
        np.flatnonzero((groups == g) & (features[:, k] > 0.35) & (data[:, 0] < 970260))
        for k in range(3)
        for g in range(4)
    ]
    theta = torch.nn.Parameter(torch.zeros((12, N, 8), dtype=torch.float64))
    opt = torch.optim.Adam([theta], lr=args.lr)
    best = None
    args.out.mkdir(parents=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str))
    for step in range(args.steps + 1):
        ref = theta.detach().numpy().copy()
        head = params(ref).reshape(3, 4, 100, 8)

        def offset(i, head=head):
            return np.tensordot(features[i], head[:, groups[i]], axes=1).astype(
                np.float32
            )

        if step % 25 == 0 or step == args.steps:
            scores, high, peak = map(
                np.array, zip(*pool.map(evaluate, [(i, offset(i)) for i in val]))
            )
            rank = (
                -int(sum(peak > fast.MAX_SPEED)),
                float(scores.mean() + 6 * high.mean()),
            )
            info = {
                "step": step,
                "n": len(val),
                "high": int(high.sum()),
                "peak": float(peak.max()),
                "score": rank[1],
            }
            print(json.dumps(info), flush=True)
            np.savez(args.out / f"ppo_{step:04d}.npz", **actor, posture=head)
            if best is None or rank > best:
                best = rank
                np.savez(args.out / "selected.npz", **actor, posture=head)
                (args.out / "selection.json").write_text(json.dumps(info))
        if step == args.steps:
            break
        std = args.std * (1.0 - 0.68 * step / args.steps)
        ids = np.r_[np.arange(12), np.arange(4) + (step % 3) * 4]
        prev = ref[ids]
        noise = rng.standard_normal(prev.shape) * std
        jobs = []
        for j, b in enumerate(ids):
            i = int(rng.choice(bins[b]))
            x = offset(i)
            pert = params(noise[j]) * features[i, b // 4]
            jobs.append((i, x + pert, x - pert))
        rewards = np.array(list(pool.map(pair, jobs)))
        delta = np.clip(rewards[:, 0] - rewards[:, 1], -8.0, 8.0)
        adv = torch.tensor(np.stack([delta, -delta])) / max(0.6, delta.std())
        exploration = torch.tensor(np.stack([noise, -noise]))
        for _ in range(4):
            change = theta[ids] - torch.tensor(prev)
            ratio = torch.exp(
                ((exploration - 0.5 * change) * change).sum((2, 3)) / std**2
            )
            loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=350)
    p.add_argument("--lr", type=float, default=0.008)
    p.add_argument("--std", type=float, default=0.098)
    p.add_argument("--seed", type=int, default=971000)
    args = p.parse_args()
    with ProcessPoolExecutor(
        12, mp_context=mp.get_context("fork"), initializer=init
    ) as pool:
        train(args, pool)
