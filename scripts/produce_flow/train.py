"""On-policy paired MuJoCo rollouts for the R13 continuous feedback policy."""

import argparse
import json

import numpy as np
import torch
from torch.distributions import Normal

from scripts.produce_smooth.runtime import OUT as PREV

from .bench import base, batch, cases, inputs, latest, pool, stats, suite
from .policy import DIM, OUT


def reward(r):
    if r["fault"]:
        return -24.0
    continuity = (
        0.0017 * r["jerk"]
        + 0.003 * r["tip_jerk"]
        + 0.28 * r["rate"]
        + 0.45 * r["rough"]
        + 0.60 * r["hand"]
        + 2.2 * r["imbalance"]
        + 0.055 * (r["axis"][3] + r["axis"][6])
        + 0.004 * (r["acc_axis"][3] + r["acc_axis"][6])
    )
    margin = (
        max(0, r["guard"] - 0.87) * 15
        + max(0, r["torque"] - 0.85) * 12
        + max(0, r["speed"] - 0.75) * 16
        + 45 * max(0, 0.018 - r["margin"])
    )
    if not r["ok"]:
        return (-6.0 if r["lift"] < 0.07 else -4.0) - margin - 0.35 * continuity
    timing = 2.8 * (2.20 - r["total"]) + 2.5 * (0.54 - r["low"]) - 7 * r["stall"]
    momentum = (
        2.4 * min(0.30, r["valley"])
        - 0.45 * min(r["dip"], 10.0)
        + 0.64 * min(0.27, r["zopen"])
        + 0.35 * min(1.3, r["up"])
    )
    flight = (
        1.75 * min(0.20, r["launch"] - 2.0)
        - 3.5 * abs(r["distance"] - 0.65)
        - 1.2 * max(0, 0.56 - r["distance"])
        - 0.45 * abs(r["rise"] - 0.06)
    )
    return 7.0 + timing + momentum + flight - continuity - margin


def train(steps=80, workers=14, count=40, seed=36347, tail=False, release=False):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    starts = base.logs() + latest()[0]
    dest = OUT / ("release" if release else "tail" if tail else ".")
    dest.mkdir(exist_ok=True, parents=True)
    start = torch.zeros(9, DIM)
    if tail:
        with np.load(OUT / "selected.npz") as f:
            start = torch.from_numpy(np.pad(f["flow"][:, 2:], ((0, 0), (0, 1))))
    if release:
        with np.load(OUT / "tail/selected.npz") as f:
            fixed = np.delete(f["flow"], 21, axis=1)
        start = torch.zeros(9, 3)
    w = torch.nn.Parameter(start)
    opt = torch.optim.Adam([w], lr=0.028 if release else 0.009 if tail else 0.014)
    dev = cases(rng, 240, 45000000)
    dev.extend(suite("latest"))
    if tail or release:
        dev.extend(suite("regression"))
        rng = np.random.default_rng(seed + (81 if release else 43))
    if release:
        dev.extend(cases(np.random.default_rng(5247), 192, 51500100))

    def objective(row):
        score = reward(row)
        if release:
            score -= 6.0 * row["recontact"]
        if (tail or release) and row["ok"]:
            score -= 0.012 * row["tip_jerk"] + 0.65 * row["hand"] + 0.001 * row["jerk"]
        return score

    xv = inputs(dev, starts)
    log = []
    best = -np.inf
    with pool(workers) as ex:
        for step in range(steps + 1):
            if step % 16 == 0 or step == steps:
                params = w.detach().numpy()
                if release:
                    params = np.column_stack((fixed, params))
                rows = batch(ex, dev, xv @ params)
                st = stats(rows)
                score = float(np.mean([objective(r) for r in rows])) - 0.18 * sum(
                    st["faults"].values()
                )
                if (tail or release) and any(k != "unsettled" for k in st["faults"]):
                    score -= 100
                log.append(dict(step=step, score=score, **st))
                print("dev", log[-1], flush=True)
                np.savez(
                    dest / f"epoch_{step:03d}.npz",
                    flow=params,
                    **dict(np.load(PREV / "r12.npz")),
                )
                if score > best:
                    best = score
                    (dest / "selected.npz").write_bytes(
                        (dest / f"epoch_{step:03d}.npz").read_bytes()
                    )
                (dest / "train.json").write_text(json.dumps(log, indent=2))
            if step == steps:
                return
            jobs = cases(
                rng,
                count,
                (51502002 if release else 47000001 if tail else 46000002)
                + step * count,
            )
            x = torch.from_numpy(inputs(jobs, starts))
            std = 0.265 - 0.16 * step / steps
            if tail:
                std *= 0.62
            with torch.no_grad():
                mu = x @ w
                eps = torch.randn_like(mu) * std
                act = torch.cat([mu + eps, mu - eps])
                xx = x.repeat(2, 1)
                old = Normal(xx @ w, std).log_prob(act).sum(-1)
            actions = act.numpy()
            if release:
                actions = np.column_stack((xx.numpy() @ fixed, actions))
            samples = batch(ex, jobs + jobs, actions)
            rewards = torch.tensor(
                [objective(r) for r in samples], dtype=torch.float32
            ).view(2, -1)
            adv = (rewards - rewards.mean(0)).flatten().clamp(-1.4, 1.4)
            adv = adv / adv.std().clamp(min=0.16)
            for _ in range(5):
                logratio = Normal(xx @ w, std).log_prob(act).sum(-1) - old
                ratio = logratio.exp()
                if (ratio - 1 - logratio).mean().item() > 0.028:
                    break
                loss = (
                    -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
                    + 0.016 * w.square().mean()
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([w], 1.0)
                opt.step()
            if step % 4 == 3:
                print(
                    "update",
                    step + 1,
                    "ok",
                    sum(r["ok"] for r in samples),
                    "avg",
                    round(rewards.mean().item(), 3),
                    flush=True,
                )


def export():
    # Compare the selected checkpoint to the same policy without preclose.
    with np.load(OUT / "selected.npz") as data:
        weights = dict(data)
    weights["flow"] = weights["flow"][:, 2:]
    np.savez(OUT / "ablation.npz", **weights)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--steps", type=int, default=80)
    cli.add_argument("--workers", type=int, default=14)
    stage = cli.add_mutually_exclusive_group()
    stage.add_argument("--tail", action="store_true")
    stage.add_argument("--release", action="store_true")
    args = cli.parse_args()
    train(**vars(args))
    if args.release:
        (OUT / "r13.npz").write_bytes((OUT / "release/selected.npz").read_bytes())
    elif args.tail:
        (OUT / "r13.npz").write_bytes((OUT / "tail/selected.npz").read_bytes())
    else:
        export()
