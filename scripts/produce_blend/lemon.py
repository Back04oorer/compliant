"""PPO on the existing lemon class embedding. Do not change inference code."""

import numpy as np
import torch
from torch.distributions import Normal

from . import bench
from .audit import read, suite, write
from .policy import OUT, RELEASE, check_base, load, project, save
from .release import reward
from .train import evaluate


def subset(jobs):
    return [j for j in jobs if j[0] % 3 == 2]


def fit():
    torch.manual_seed(8083)
    torch.set_num_threads(1)
    rng = np.random.default_rng(8083)
    original = load(OUT / "r15b.npz")
    base = check_base()
    hard = [
        j
        for group in ("random", "shake")
        for j, r in zip(suite(group), read(group + "_r15b"), strict=True)
        if r["name"] == "lemon" and r["recontact"]
    ]
    starts = bench.prev.old.base.logs() + bench.prev.old.latest()[0]

    def obs(jobs):
        ctx = bench.prev.old.inputs(jobs, starts)
        if not np.allclose(ctx[:, -1], 0.54):
            raise ValueError("wrong fruit embedding")
        return ctx

    dev = subset(suite("dev") + suite("latest"))
    xdev = obs(dev)
    w = torch.nn.Parameter(torch.zeros(RELEASE))
    opt = torch.optim.Adam([w], lr=0.085)
    log = []
    best = -np.inf
    with bench.pool(14) as ex:
        for i in range(51):
            if i % 10 == 0:
                mat = original.copy()
                mat[-1, -RELEASE:] += w.detach().numpy() / xdev[0, -1]
                rows = bench.batch(ex, dev, xdev @ base, project(xdev, mat))
                item = evaluate(rows, reward, "lemon", i)
                log.append(item)
                write("lemon", log)
                if item["value"] > best:
                    best = item["value"]
                    save(OUT / "r15c.npz", mat)
            if i == 50:
                return
            jobs = subset(bench.cases(rng, 54, 89220000 + i * 60))
            jobs.extend(hard[k] for k in rng.choice(len(hard), 6, replace=False))
            x = obs(jobs)
            sigma = 0.52 - 0.32 * (i / 50)
            with torch.no_grad():
                eps = torch.randn(len(jobs), RELEASE) * sigma
                act = torch.cat([w + eps, w - eps])
                before = Normal(w, sigma).log_prob(act).sum(-1)
            z = np.tile(project(x, original), (2, 1))
            z[:, -RELEASE:] += act.numpy()
            rows = bench.batch(ex, jobs + jobs, np.tile(x @ base, (2, 1)), z)
            vals = torch.tensor([reward(r) for r in rows], dtype=torch.float32).view(
                2, -1
            )
            adv = (vals - vals.mean(0)).flatten().clamp(-6, 6)
            adv = adv / adv.std().clamp(min=0.7)
            for _ in range(4):
                delta = Normal(w, sigma).log_prob(act).sum(-1) - before
                ratio = delta.exp()
                if (ratio - 1 - delta).mean().item() > 0.05:
                    break
                loss = (
                    -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
                    + 0.003 * w.square().mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()


if __name__ == "__main__":
    fit()
