"""Clipped PPO with paired exploration on measured start and timing distributions."""

import numpy as np
import torch
from torch.distributions import Normal

from . import bench
from .policy import DIM, OUT


def reward(r):
    if r["fault"] or max(r["guard"], r["torque"], r["speed"]) >= 1:
        return -60.0
    if not r["ok"]:
        return -24.0
    return (
        12
        - 33 * r["extra"]
        - 3.5 * r["pick"]
        - 9 * r["upward"]
        - 0.25 * r["variation"]
        - 1.5 * r["recontact"]
        - 0.018 * r["tip_jerk"]
        - 2 * abs(r["distance"] - 0.65)
        - 38 * abs(r["back"] - 0.082)
        - 24 * abs(r["cross"])
        - 26 * abs(r["drop18"] - 0.018)
        - 12 * r["end"]
        - 10 * max(0, r["peak18"] - 0.58)
        - 22 * max(0, r["guard"] - 0.84)
    )


def train(steps=60, refine=False):
    torch.set_num_threads(1)
    torch.manual_seed(18919)
    train = bench.cases(steps * 20, 901242, 121200000)
    dev = bench.cases(180, 210692, 123000000)
    w = torch.nn.Parameter(torch.zeros(4, DIM))
    scale = torch.tensor([1.0, 0.4, 0.6, 0.42])[:, None]
    name = "r18b" if refine else "r18"
    prefix = "fast_" if refine else ""
    if refine:
        train = bench.cases(steps * 20, 803120, 122100000)
        dev = bench.cases(300, 29085, 123600000)
        with torch.no_grad():
            w.copy_(torch.from_numpy(np.load(OUT / "r18.npz")["efficiency"]) / scale)
    opt = torch.optim.Adam([w], lr=0.032)
    best = -np.inf
    with bench.pool() as ex:
        rows = bench.batch(ex, train)
        bench.report(prefix + "train_base", rows)
        ref = bench.report(prefix + "dev_base", bench.batch(ex, dev))
        for i in range(steps + 1):
            if i % 10 == 0:
                mat = (scale * w).detach().numpy()
                d = bench.batch(ex, dev, mat)
                stats = bench.report(f"{prefix}dev_{i}", d)
                np.savez(OUT / f"{prefix}epoch_{i}.npz", efficiency=mat)
                value = (
                    np.mean([reward(r) for r in d if r["ok"]])
                    + 0.075 * (stats["ok"] - ref["ok"])
                    - 0.04 * stats["recontact"]
                    - 100 * len(stats["hard"])
                )
                if refine:
                    value -= (
                        22 * stats["pick"]
                        + 0.06 * stats["tip_jerk"]
                        + 0.3 * stats["variation"]
                    )
                if value > best:
                    best = value
                    np.savez(OUT / f"{name}.npz", efficiency=mat)
                if i == steps:
                    break
            jobs = train[i * 20 : i * 20 + 20]
            obs = torch.tensor([r["obs"] for r in rows[i * 20 : i * 20 + 20]])
            state = obs.repeat(2, 1)
            sigma = (0.19 - 0.09 * i / steps) if refine else 0.26 - 0.13 * i / steps
            with torch.no_grad():
                mu = obs @ (scale * w)
                noise = torch.randn_like(mu) * sigma
                samples = torch.cat((mu + noise, mu - noise))
                old = Normal(state @ (scale * w), sigma).log_prob(samples).sum(-1)
            d = bench.batch(ex, jobs + jobs, actions=samples.numpy())
            np.testing.assert_allclose(state.numpy(), [r["obs"] for r in d], atol=1e-5)
            scores = torch.tensor([reward(r) for r in d], dtype=torch.float32).view(
                2, -1
            )
            if refine:
                scores -= torch.tensor(
                    [16 * r["pick"] + 0.22 * r["variation"] for r in d]
                ).view(2, -1)
            adv = (scores - scores.mean(0)).clamp(-1, 1).flatten()
            adv /= adv.std().clamp_min(0.15)
            for _ in range(5):
                lr = Normal(state @ (scale * w), sigma).log_prob(samples).sum(-1) - old
                ratio = lr.exp()
                if (ratio - 1 - lr).mean().item() > 0.06:
                    break
                loss = (
                    -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
                    + 0.013 * w.square().mean()
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([w], 1.0)
                opt.step()


if __name__ == "__main__":
    import sys

    train(refine="--refine" in sys.argv)
