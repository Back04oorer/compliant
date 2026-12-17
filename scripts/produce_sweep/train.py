"""Paired on-policy optimization over the whole pickup and throw."""

import argparse
import json

import numpy as np
import torch
from torch.distributions import Normal

from .bench import batch, old, pool, stats, suite
from .policy import DIM, OUT, pack


def reward(r):
    if r["fault"]:
        return -40.0
    limit = (
        12 * max(0, r["guard"] - 0.87)
        + 14 * max(0, r["torque"] - 0.85)
        + 20 * max(0, r["speed"] - 0.75)
        + 55 * max(0, 0.018 - r["margin"])
    )
    if not r["ok"]:
        return -6 - 2 * r["recontact"] - 1.5 * int(r["status"] == "veto") - limit
    duration = (
        3.0 * (2.15 - r["total"]) + 4 * (0.5 - r["idle"]) + 2 * (0.46 - r["close"])
    )
    continuity = (
        14 * r["back"]
        + 3 * r["drop"]
        + 2 * r["fraction"]
        + 1.4 * r["path"]
        + 0.9 * r["hand"]
        + 2 * r["finish"]
        + 0.003 * r["jerk"]
        + 0.009 * r["tip_jerk"]
        + 0.002 * r["jerk_out"]
    )
    flight = (
        2.5 * min(0.08, r["launch"] - 2.04)
        - 6 * abs(r["distance"] - 0.65)
        - 6 * max(0, 0.56 - r["distance"])
        - 0.8 * abs(r["rise"] - 0.06)
    )
    return (
        12
        + duration
        - continuity
        + flight
        - limit
        - 0.3 * min(8, r["dip"])
        + min(0.3, r["valley"])
    )


def evaluate(ex, jobs, x, params, step, dest):
    rows = batch(ex, jobs, x @ params)
    st = stats(rows)
    hard = [
        (r["seed"], r["fault"])
        for r in rows
        if r["fault"] and r["fault"] != "unsettled"
    ]
    score = float(np.mean([reward(r) for r in rows])) - 100 * len(hard)
    print(
        step,
        "dev",
        st["ok"],
        hard,
        round(score, 3),
        *[
            st[k]
            for k in (
                "close",
                "idle",
                "back",
                "drop",
                "distance",
                "launch",
                "tip_jerk",
                "guard",
                "torque",
            )
        ],
        flush=True,
    )
    pack(dest / f"step_{step:03}.npz", params)
    return dict(step=step, score=score, hard=hard, **st)


def train(steps=80, workers=14, count=40, seed=67694):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    starts = old.base.logs() + old.latest()[0]
    dev = old.cases(rng, 240, 61100100) + suite("latest") + suite("edge")
    xv = old.inputs(dev, starts)
    w = torch.nn.Parameter(torch.zeros(9, DIM))
    optimizer = torch.optim.Adam([w], lr=0.017)
    log = []
    best = -np.inf
    OUT.mkdir(parents=True, exist_ok=True)
    with pool(workers) as ex:
        for i in range(steps + 1):
            if not i % 16 or i == steps:
                sample = evaluate(ex, dev, xv, w.detach().numpy(), i, OUT)
                log.append(sample)
                (OUT / "train.json").write_text(json.dumps(log, indent=2))
                if sample["score"] > best:
                    best = sample["score"]
                    pack(OUT / "selected.npz", w.detach().numpy())
            if i == steps:
                break
            jobs = old.cases(rng, count, 61200000 + i * count)
            x = torch.from_numpy(old.inputs(jobs, starts))
            sigma = 0.29 - 0.17 * i / steps
            with torch.no_grad():
                mu = x @ w
                noise = torch.randn_like(mu) * sigma
                actions = torch.cat((mu + noise, mu - noise))
                xx = x.repeat(2, 1)
                before = Normal(xx @ w, sigma).log_prob(actions).sum(-1)
            rows = batch(ex, jobs + jobs, actions.numpy())
            returns = torch.tensor(
                [reward(r) for r in rows], dtype=torch.float32
            ).reshape(2, -1)
            adv = (returns - returns.mean(0)).clamp(-2.4, 2.4).flatten()
            adv = adv / adv.std().clamp(min=0.25)
            for _ in range(5):
                delta = Normal(xx @ w, sigma).log_prob(actions).sum(-1) - before
                ratio = delta.exp()
                if (ratio - 1 - delta).mean().item() > 0.035:
                    break
                loss = (
                    -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
                    + 0.014 * w.square().mean()
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([w], 1.0)
                optimizer.step()
            if (i + 1) % 4 == 0:
                print(
                    "update",
                    i + 1,
                    round(returns.mean().item(), 2),
                    sum(r["ok"] for r in rows),
                    flush=True,
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--steps", type=int, default=80)
    cli.add_argument("--workers", type=int, default=14)
    train(**vars(cli.parse_args()))
