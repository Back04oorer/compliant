"""Train the joint and finger feedback residual with paired clipped PPO."""

import sys

import numpy as np

from .bench import OUT, b, batch, dev, policy, save, stats


def reward(r):
    m = r["timing"]
    if r["hard"]:
        return -22.0
    if m is None:
        return -10.0
    return (
        6.0 * r["ok"]
        + 2.0 * r["first"]
        - 2.0 * r["recontact"]
        - 2.0 * r["retries"]
        - 2.0 * bool(r["bridge_rejects"])
        - 0.012 * m["down"]
        - 0.006 * m["close"]
        - 0.004 * m["free"]
        - 0.65 * min(r["total"], 4.0)
        - 0.03 * r["tipjerk"]
        - 14.0 * max(0.0, m["near"] - 0.33)
        - 8.0 * max(0.0, m["peak"] - 0.63)
        - 1900.0 * max(0.0, 0.019 - m["min_z"])
        - 4.0 * abs(r["distance"] - 0.63)
        - 10.0 * max(0.0, r["guard"] - 0.83)
    )


def refined(r):
    m = r["timing"]
    if r["hard"]:
        return -30.0
    if m is None:
        return -16.0
    return (
        8 * r["ok"]
        + 3 * r["first"]
        - 3 * r["recontact"]
        - 5 * r["retries"]
        - 5 * bool(r["bridge_rejects"])
        - 0.011 * m["down"]
        - 0.009 * m["close"]
        - 0.004 * m["free"]
        - 0.8 * min(r["total"], 4.0)
        - 0.035 * r["tipjerk"]
        - 22 * max(0.0, m["near"] - 0.32)
        - 14 * max(0.0, m["peak"] - 0.59)
        - 1900 * max(0.0, 0.019 - m["min_z"])
        - 5 * abs(r["distance"] - 0.63)
        - 12 * max(0.0, r["guard"] - 0.83)
        - 0.005 * r["jerk"]
    )


def learn(refine=False):
    import torch
    from torch.distributions import Normal

    torch.set_num_threads(1)
    torch.manual_seed(23366 if refine else 23343)
    n = 12
    steps = 36 if refine else 48
    raw = (
        b.sample(n * steps, 13977, 315300000)
        if refine
        else b.sample(n * steps, 11347, 313200000)
    )
    train = b.prepare(raw)
    val = b.prepare(b.sample(144, 25777, 315600000)) if refine else dev()
    score_fn = refined if refine else reward
    prefix = "fine" if refine else ""
    feat = torch.from_numpy(
        np.array(
            [
                policy.features(policy.NAMES[i % 3], p[:2], p[2])
                for i, (_, p, *_) in enumerate(raw)
            ]
        )
    )
    w = torch.zeros(policy.SHAPE)
    w[0] = torch.tensor([0.44, 0.18, 0.0, 0.0, 0.36, 0.08, 0.64])
    w[3, 4] = -0.35
    if refine:
        with np.load(OUT / "selected.npz") as base:
            w = torch.from_numpy(
                base["w"] * np.array([0.74, 1.0, 1.0, 1.0, 0.74, 0.74, 0.5], np.float32)
            )
    w = torch.nn.Parameter(w)
    opt = torch.optim.Adam([w], lr=0.016 if refine else 0.030)
    best = -np.inf
    with b.pool(12, "train") as ex:
        for i in range(steps + 1):
            mat = w.detach().numpy().copy()
            if i % 12 == 0:
                rows = batch(ex, val, mat)
                score = np.mean([score_fn(r) for r in rows]) - sum(
                    r["hard"] for r in rows
                )
                print(
                    "dev",
                    i,
                    round(score, 4),
                    stats(rows),
                    np.round(mat[0], 2),
                    flush=True,
                )
                np.savez(OUT / f"{prefix}epoch{i}.npz", w=mat, epoch=i)
                save(f"{prefix}dev{i}.json", rows)
                if score > best:
                    best = score
                    np.savez(OUT / (prefix + "selected.npz"), w=mat, epoch=i)
                if i == steps:
                    break
            idx = slice(i * n, (i + 1) * n)
            x = feat[idx].repeat(2, 1)
            sigma = 0.15 - 0.08 * i / steps if refine else 0.22 - 0.12 * i / steps
            with torch.no_grad():
                eps = torch.randn(n, policy.SHAPE[1]) * sigma
                mu = x @ w
                u = mu + torch.cat([eps, -eps])
                prev = Normal(mu, sigma).log_prob(u).sum(-1)
            rows = batch(ex, train[idx] * 2, mat, u.numpy())
            rew = torch.tensor([score_fn(r) for r in rows], dtype=torch.float32).view(
                2, n
            )
            adv = (rew - rew.mean(0)).clamp(-1.3, 1.3).flatten()
            adv /= adv.std().clamp_min(0.08)
            for _ in range(4):
                log = Normal(x @ w, sigma).log_prob(u).sum(-1) - prev
                ratio = log.exp()
                if (ratio - 1 - log).mean().item() > 0.045:
                    break
                loss = (
                    -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                    + 0.18 * w.square().mean()
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([w], 1.0)
                opt.step()
            if i % 6 == 5:
                print("train", i + 1, stats(rows), flush=True)


if __name__ == "__main__":
    learn(sys.argv[1:] == ["--refine"])
