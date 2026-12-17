"""Paired on-policy PPO for context-conditioned feedback and motor coordination."""

import argparse
import json

import numpy as np
import torch
from torch.distributions import Normal

from . import bench
from .policy import GRIP, OUT, SCALE, check_base, project, save


def cost(r):
    return (
        15 * max(0, r["guard"] - 0.87)
        + 20 * max(0, r["torque"] - 0.86)
        + 30 * max(0, r["speed"] - 0.77)
        + 65 * max(0, 0.017 - r["margin"])
    )


def grip(r):
    if r["fault"]:
        return -55.0
    if not r["ok"]:
        return -5 - 8.0 * (r["status"] == "veto") - 1.0 * r["recontact"] - cost(r)
    return (
        9
        + 7 * (0.4 - r["close"])
        + 7 * (0.2 - r["idle"])
        + 2 * (2 - r["total"])
        - 2 * abs(0.65 - r["distance"])
        - cost(r)
    )


def evaluate(rows, reward, stage, step):
    st = bench.stats(rows)
    hard = [
        (r["seed"], r["fault"]) for r in rows if r["fault"] not in ("", "unsettled")
    ]
    value = float(np.mean([reward(r) for r in rows])) - 100 * len(hard)
    print(
        stage,
        step,
        round(value, 3),
        st["ok"],
        st["n"],
        st["veto"],
        hard[:4],
        *[
            st[k]
            for k in (
                "close",
                "idle",
                "entry",
                "notch",
                "drop",
                "total",
                "tip_jerk",
                "distance",
                "guard",
                "torque",
            )
        ],
        flush=True,
    )
    return dict(step=step, value=value, hard=hard, **st)


def learn(
    stage,
    steps,
    workers,
    seed,
    width,
    reward,
    frozen=None,
    count=32,
    lr=0.032,
    replay=None,
    extra=(),
):
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    baseline = check_base()
    starts = bench.prev.old.base.logs() + bench.prev.old.latest()[0]

    def obs(jobs):
        return bench.prev.old.inputs(jobs, starts)

    dev = (
        bench.cases(rng, 192, 71300000)
        + bench.suite("latest")
        + bench.suite("edge")
        + [bench.suite("new")[733]]
    )
    dev.extend(extra)
    xd = obs(dev)
    pd = xd @ baseline
    w = torch.nn.Parameter(torch.zeros(len(SCALE), width))
    opt = torch.optim.Adam([w], lr=lr)

    def weights():
        m = w.detach().numpy() * SCALE[:, None]
        return m if frozen is None else np.column_stack((frozen, m))

    log = []
    best = -np.inf
    with bench.pool(workers) as ex:
        for i in range(steps + 1):
            if i % 10 == 0 or i == steps:
                mat = weights()
                rows = bench.batch(ex, dev, pd, project(xd, mat))
                item = evaluate(rows, reward, stage, i)
                log.append(item)
                (OUT / f"{stage}.json").write_text(json.dumps(log, indent=2))
                save(OUT / f"{stage}_{i:03}.npz", mat)
                if item["value"] > best:
                    best = item["value"]
                    save(OUT / f"{stage}.npz", mat)
            if i == steps:
                return
            jobs = bench.cases(
                rng, count, 72000000 + i * count + int(seed % 1000) * 10000
            )
            if replay:
                jobs[-8:] = [
                    replay[j] for j in rng.choice(len(replay), 8, replace=False)
                ]
            x = obs(jobs)
            xx = torch.from_numpy(x * SCALE)
            state = xx.repeat(2, 1)
            sigma = 0.34 - 0.20 * i / steps
            with torch.no_grad():
                base = xx @ w
                noise = torch.randn_like(base) * sigma
                action = torch.cat([base + noise, base - noise])
                before = Normal(state @ w, sigma).log_prob(action).sum(-1)
            az = action.numpy()
            if frozen is not None:
                az = np.column_stack((np.tile(project(x, frozen), (2, 1)), az))
            rows = bench.batch(ex, jobs + jobs, np.tile(x @ baseline, (2, 1)), az)
            returns = torch.tensor([reward(r) for r in rows], dtype=torch.float32).view(
                2, -1
            )
            adv = (returns - returns.mean(0)).clamp(-3.5, 3.5).flatten()
            adv = adv / adv.std().clamp(min=0.4)
            for _ in range(5):
                logp = Normal(state @ w, sigma).log_prob(action).sum(-1) - before
                ratio = logp.exp()
                if (ratio - 1 - logp).mean().item() > 0.045:
                    break
                loss = (
                    -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
                    + 0.012 * w.square().mean()
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([w], 1.0)
                opt.step()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=14)
    cli.add_argument("--steps", type=int, default=60)
    args = cli.parse_args()
    learn("grip", args.steps, args.workers, 85161, GRIP, grip)
