"""Paired clipped PPO for wrist orientation and grasp residuals. Simulation only."""

import numpy as np

from scripts.produce_wrist.policy import NAMES, features
from scripts.produce_wrist.runtime import load_network

from . import survey as s
from . import variant as v


def strips(n, seed, offset, focus=False):
    rng = np.random.default_rng(seed)
    poses = []
    for i in range(n):
        while True:
            x = rng.uniform(-0.55, -0.26)
            y = rng.uniform(
                *[(0.135, 0.185), (-0.215, -0.165), (-0.165, 0.135)][(i // 3) % 3]
            )
            yaw = rng.uniform(-np.pi, np.pi)
            if focus and i % 3 == 2 and rng.random() < 0.62:
                x = rng.uniform(-0.445, -0.275)
                y = rng.uniform(0.142, 0.185)
                yaw = rng.uniform(0.55, 1.14) - rng.integers(2) * np.pi
            if v.region((x, y), yaw):
                break
        poses.append([x, y, yaw])
    return s.jobs(poses, offset, seed + 1)


def inputs(tasks):
    select = load_network()
    out = []
    for i, p, *_ in tasks:
        obs = features(p[:2], p[2], NAMES[i % 3])
        out.append(v.state(obs, select(obs)))
    return np.array(out, dtype=np.float32)


def reward(r):
    gap = max(0.0, 0.035 - r["reserve"][5]) / 0.035
    success = r["ok"]
    return (
        4 * success
        + 1.8 * r["first"]
        + 1.3 * (r["lift"] >= 0.07)
        + 0.6 * r["near"]
        - 1.6 * gap**2
        - 10 * r["hard"]
        - 1.3 * bool(r["bridge_rejects"])
        - 0.7 * r["recontact"]
        - 0.26 * r["retries"]
        - 0.09 * r["total"]
        - 0.14 * min(2, r["error"] / 0.02)
        - 0.10 * min(2, r["tipjerk"] / 75)
        - (1.9 * abs(r["distance"] - 0.62) if success else 0)
    )


def metrics(rs):
    return (
        len(rs),
        sum(r["ok"] for r in rs),
        sum(r["hard"] for r in rs),
        sum(bool(r["bridge_rejects"]) for r in rs),
        sum(r["reserve"][5] < 0.01 for r in rs),
        round(np.mean([reward(r) for r in rs]), 4),
    )


def learn(steps=56, n=18):
    import torch
    from torch.distributions import Normal

    torch.manual_seed(2106)
    torch.set_num_threads(1)
    tasks = strips(n * steps, 132726, 255000000, True)
    obs = torch.from_numpy(inputs(tasks))
    packed = s.bench.base.base.b.prepare(tasks)
    dev = s.bench.base.base.b.prepare(strips(180, 728641, 257100000, True))
    w = torch.nn.Parameter(torch.zeros(v.SHAPE))
    optim = torch.optim.Adam([w], lr=0.022)
    best = -1e9
    with v.pool() as ex:
        for i in range(steps + 1):
            if i % 14 == 0:
                mat = w.detach().numpy().copy()
                rs = v.batch(ex, dev, mat)
                v.save(f"dev_{i}", rs)
                score = metrics(rs)
                print(i, score, flush=True)
                np.savez(s.OUT / f"epoch_{i}.npz", w=mat, epoch=i)
                rank = score[-1] - 2.0 * score[2] - 0.01 * score[3] - 0.025 * score[4]
                if rank > best:
                    best = rank
                    np.savez(s.OUT / "head.npz", w=mat, epoch=i)
                if i == steps:
                    break
            sub = slice(n * i, n * (i + 1))
            x = obs[sub].repeat(2, 1)
            pairs = packed[sub] * 2
            sigma = 0.21 - 0.111 * i / steps
            with torch.no_grad():
                mu = x @ w
                noise = torch.randn(n, v.SHAPE[1]) * sigma
                samples = mu + torch.cat([noise, -noise])
                old = Normal(mu, sigma).log_prob(samples).sum(-1)
            rs, xx = zip(
                *v.batch(ex, pairs, w.detach().numpy(), actions=samples.numpy()),
                strict=True,
            )
            np.testing.assert_allclose(x.numpy(), np.asarray(xx), atol=1e-5)
            val = torch.tensor([reward(r) for r in rs], dtype=torch.float32).view(2, n)
            adv = (val - val.mean(0)).clamp(-3, 3).flatten()
            adv /= adv.std().clamp_min(0.15)
            for _ in range(5):
                lr = Normal(x @ w, sigma).log_prob(samples).sum(-1) - old
                ratio = lr.exp()
                if (ratio - 1 - lr).mean().item() > 0.035:
                    break
                loss = (
                    -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
                    + 0.025 * w.square().mean()
                )
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([w], 1.0)
                optim.step()
            if i % 4 == 3:
                print("train", i + 1, metrics(rs), flush=True)


if __name__ == "__main__":
    learn()
