"""Paired, clipped PPO on a short causal residual. No runtime physics input."""

import numpy as np

from scripts.produce_wrist.policy import NAMES

from . import bench as b
from .measure import OUT
from .policy import SHAPE, features


def score(r):
    if r["hard"]:
        return -20.0
    m = r["post"]
    if m is None:
        return -8.0
    return (
        6 * r["ok"]
        - 3 * r["recontact"]
        - 8 * abs(r["distance"] - 0.62)
        - 0.12 * m["brake"]
        - 0.07 * m["accel"]
        - 0.007 * m["jerk"]
        - 0.0018 * m["joint_jerk"]
        - 4.5 * max(0, 0.23 - m["dip"])
        - 3 * m["slow"]
        - 12 * max(0, m["coast"] - 0.178)
        - 15 * max(0, 0.13 - m["coast"])
        - 19 * abs(m["back"] - 0.08)
        - 0.9 * m["endq"]
        - 2 * m["end"]
        - 9 * max(0, m["height"] - 0.62)
        - 1.5 * max(0, m["length"] - 0.44)
        - 7 * max(0, 0.022 - r["margin"])
    )


def paired(r, base):
    a, c = base["post"], r["post"]
    value = score(r)
    if c is None or a is None:
        return value
    error = np.array(c["final"]) - a["final"]
    return (
        value
        - 24 * np.linalg.norm(error)
        - 8 * max(0, c["height"] - a["height"] - 0.03)
        - 10 * max(0, c["length"] - a["length"] - 0.035)
        - 3 * max(0, 0.17 - c["dip"])
        - 3 * (r["recontact"] and not base["recontact"])
        - 0.7 * max(0, c["endq"] - 0.012)
    )


def learn(steps=64, n=15, *, refine=False):
    import torch
    from torch.distributions import Normal

    torch.manual_seed(2212 if refine else 2207)
    torch.set_num_threads(1)
    raw = (
        b.sample(210, 81855, 275100000)
        if refine
        else b.sample(n * steps, 210571, 272400000)
    )
    packed = b.prepare(raw)
    dev = b.prepare(b.sample(84, 81310, 273000000))
    feat = torch.from_numpy(np.array([features(p, NAMES[i % 3]) for i, p, *_ in raw]))
    weights = torch.zeros(SHAPE)
    if refine:
        with np.load(OUT / "coast.npz") as cp:
            weights = torch.from_numpy(cp["w"].copy())
    w = torch.nn.Parameter(weights)
    optim = torch.optim.Adam([w], lr=0.021 if refine else 0.033)
    best = -np.inf
    interval = 14 if refine else 16
    prefix, name = ("fine", "selected") if refine else ("epoch", "coast")
    with b.pool(11) as ex:
        if refine:
            train_base = b.batch(ex, packed)
            dev_base = b.batch(ex, dev)
        for i in range(steps + 1):
            mat = w.detach().numpy().copy()
            if i % interval == 0 or i == steps:
                rows = b.batch(ex, dev, mat)
                if refine:
                    rank = np.mean(
                        [paired(r, a) for r, a in zip(rows, dev_base, strict=True)]
                    )
                    shift = np.mean(
                        [
                            np.linalg.norm(
                                np.array(r["post"]["final"]) - a["post"]["final"]
                            )
                            for r, a in zip(rows, dev_base, strict=True)
                            if r["ok"] and a["ok"]
                        ]
                    )
                    print("shift cm", round(100 * shift, 2), end=" ")
                else:
                    rank = np.mean([score(r) for r in rows])
                rank -= sum(r["hard"] for r in rows)
                print(i, round(float(rank), 4), b.stats(rows), flush=True)
                np.savez(OUT / f"{prefix}{i}.npz", w=mat, epoch=i)
                if rank > best:
                    np.savez(OUT / f"{name}.npz", w=mat, epoch=i)
                    best = rank
                if i == steps:
                    break
            start = (i * n) % len(raw)
            sl = slice(start, start + n)
            x = feat[sl].repeat(2, 1)
            sigma = 0.139 - 0.091 * i / steps if refine else 0.205 - 0.135 * i / steps
            with torch.no_grad():
                mu = x @ w
                noise = torch.randn(n, SHAPE[1]) * sigma
                z = mu + torch.cat([noise, -noise])
                old = Normal(mu, sigma).log_prob(z).sum(-1)
            rs = b.batch(ex, packed[sl] * 2, mat, z.numpy())
            vals = (
                [paired(r, c) for r, c in zip(rs, train_base[sl] * 2, strict=True)]
                if refine
                else [score(r) for r in rs]
            )
            rewards = torch.tensor(vals, dtype=torch.float32).view(2, n)
            adv = (rewards - rewards.mean(0)).clamp(-2, 2).flatten()
            adv /= adv.std().clamp_min(0.09)
            for _ in range(4):
                log = Normal(x @ w, sigma).log_prob(z).sum(-1) - old
                ratio = log.exp()
                if (ratio - 1 - log).mean().item() > 0.045:
                    break
                loss = (
                    -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                    + 0.12 * w.square().mean()
                )
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([w], 1.0)
                optim.step()
            if i % 8 == 7:
                print("train", i + 1, b.stats(rs), flush=True)


if __name__ == "__main__":
    learn()
