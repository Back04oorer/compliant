"""Paired on-policy clipped PPO for seven-axis feedback adaptation."""

import argparse
import json

import numpy as np
import torch
from torch.distributions import Normal

from scripts.produce_wrist.runtime import load_network

from .bench import OUT, batch, cases, logs, pool, stats
from .policy import DIM, NAMES, context


def reward(r):
    if r["fault"]:
        return -18.0
    ok = r["ok"]
    smooth = (
        0.48 * r["rough"]
        + 0.26 * r["rms"]
        + 0.085 * r["transition"]
        + 0.08 * r["peak_step"]
        + 0.0016 * r["jerk"]
        + 0.03 * r["acc"]
    )
    limit = (
        14.0 * max(0, r["guard"] - 0.88)
        + 18.0 * max(0, r["speed"] - 0.78)
        + 8.0 * max(0, r["torque"] - 0.86)
        + 45.0 * max(0, 0.015 - r["margin"])
    )
    if not ok:
        return (-3.5 if r["lift"] < 0.07 else -1.5) - 0.55 * smooth - limit
    tempo = (
        3.4 * (2.20 - r["total"])
        + 1.8 * (1.42 - r["pick"])
        + 0.9 * min(0.28, r["launch"] - 2.0)
        + 0.8 * min(0.1, r["vy"] - 1.70)
    )
    return (
        5.0
        + tempo
        - smooth
        - limit
        - 0.9 * abs(r["distance"] - 0.65)
        - 0.008 * r["work"]
    )


def features(jobs, starts):
    return torch.from_numpy(
        np.stack([context(NAMES[s % 3], p, starts[j][3]) for s, p, j, *_ in jobs])
    )


def tempo_reward(r):
    value = reward(r)
    if r["fault"]:
        return value
    if r["ok"]:
        value += 9.0 * np.clip(2.15 - r["total"], -0.22, 0.22)
        value += 1.0 * min(0.28, r["launch"] - 2.0)
    return value - 6.0 * max(r["guard"] - 0.85, 0.0)


def main(steps=80, workers=16, tempo=False, reserve=False, reach=False, height=False):
    OUT.mkdir(exist_ok=True)
    tag = (
        "height_"
        if height
        else "reach_"
        if reach
        else "reserve_"
        if reserve
        else "tempo_"
        if tempo
        else ""
    )
    seed, dev_start, train_start = {
        "": (51324, 32000001, 33000000),
        "tempo_": (51588, 34000002, 35000001),
        "reserve_": (52581, 36000000, 36200001),
        "reach_": (54197, 38100000, 38200002),
        "height_": (54457, 39100002, 39200001),
    }[tag]
    reach = reach or height
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    score = tempo_reward if tempo or reserve or reach else reward
    torch.set_num_threads(1)
    starts = logs()
    w = load_network().w
    coef = torch.nn.Parameter(torch.zeros(9, DIM))
    with torch.no_grad():
        coef[0] = torch.tensor(
            [0.33, 0.27, 0.0, 0.0, -0.52, -0.52, -0.38, -0.33, 0.05, 0.15, 0.22, 0.18]
        )
    if reach:
        frozen = torch.from_numpy(np.load(OUT / "combined.npz")["coef"])
        coef = torch.nn.Parameter(torch.zeros(9, 8 if height else 2))
        with torch.no_grad():
            coef[0] = torch.tensor(
                [0.48, 0.37, -0.13, -0.10, 0.10, 0.13, -0.1, -0.06]
                if height
                else [0.31, 0.27]
            )
    elif reserve:
        init = np.pad(np.load(OUT / "selected.npz")["coef"], ((0, 0), (0, 8)))
        init[0, 10:] = [0.35, 0.25, 0.0, 0.0, 0.15, 0.1, 0.18, 0.05, -0.22, -0.12]
        coef = torch.nn.Parameter(torch.from_numpy(init))
    elif tempo:
        init = np.pad(np.load(OUT / "selected.npz")["coef"], ((0, 0), (0, 6)))
        init[0, 10:] = [0.30, 0.20, 0.24, 0.08, -0.2, -0.2, 0.12, 0.12]
        coef = torch.nn.Parameter(torch.from_numpy(init))
    opt = torch.optim.Adam([coef], lr=0.022)
    dev = cases(rng, 288, offset=dev_start)
    if height:
        from .evaluate import suite

        dev += suite("regression")
    if tempo or reserve or reach:
        dev.extend(
            [
                (34005000 + 3 * i + NAMES.index(n), p, i, 0.0, True, 0.0, "normal")
                for i, (_, _, _, _, p, n) in enumerate(starts)
            ]
        )
    xv = features(dev, starts)
    # Only the original first-stage run used r10's reacquisition gate.
    # Reproduce it here. All model comparisons use r11b on every attempt.
    with pool(workers, legacy_retry=not tag) as ex:
        log = []
        best = -np.inf
        for epoch in range(steps + 1):
            if epoch % 16 == 0 or epoch == steps:
                all_coef = torch.cat([frozen, coef], dim=1) if reach else coef
                rows = batch(ex, dev, (xv @ all_coef).detach().numpy())
                st = stats(rows)
                metric = (
                    float(np.mean([score(r) for r in rows]))
                    + 1.5 * st["ok"] / len(rows)
                    - st["fault"] * 0.15
                )
                log.append(dict(epoch=epoch, metric=metric, **st))
                print("dev", log[-1], flush=True)
                for file in [f"epoch_{epoch:03d}"] + (
                    ["selected"] if metric > best else []
                ):
                    np.savez(
                        OUT / f"{tag}{file}.npz", coef=all_coef.detach().numpy(), **w
                    )
                best = max(best, metric)
                (OUT / f"{tag}train.json").write_text(json.dumps(log, indent=2))
            if epoch == steps:
                break
            jobs = cases(
                rng,
                48,
                offset=train_start + epoch * 48,
                edge=0.35,
            )
            x = features(jobs, starts)
            sigma = 0.36 - 0.18 * epoch / steps
            with torch.no_grad():
                mu = x @ coef
                noise = torch.randn_like(mu) * sigma
                action = torch.cat([mu + noise, mu - noise])
                xx = x.repeat(2, 1)
                old = Normal(xx @ coef, sigma).log_prob(action).sum(1)
            inputs = torch.cat([xx @ frozen, action], dim=1) if reach else action
            rows = batch(ex, jobs + jobs, inputs.numpy())
            rew = torch.tensor([score(r) for r in rows], dtype=torch.float32).reshape(
                2, -1
            )
            adv = (rew - rew.mean(0)).flatten().clamp(-1.6, 1.6)
            adv = adv / adv.std().clamp(min=0.18)
            for _ in range(5):
                lp = Normal(xx @ coef, sigma).log_prob(action).sum(1)
                ratio = (lp - old).exp()
                if (ratio - 1 - (lp - old)).mean().item() > 0.028:
                    break
                loss = (
                    -torch.minimum(ratio * adv, ratio.clamp(0.80, 1.20) * adv).mean()
                    + 0.018 * coef.square().mean()
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([coef], 1.0)
                opt.step()
            if epoch % 4 == 3:
                print(
                    "update",
                    epoch + 1,
                    "avg",
                    round(float(rew.mean()), 3),
                    "ok",
                    sum(r["ok"] for r in rows),
                    "bias",
                    coef[0].detach().numpy().round(2),
                    flush=True,
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--steps", type=int, default=80)
    stage = cli.add_mutually_exclusive_group()
    stage.add_argument("--height", action="store_true")
    stage.add_argument("--reach", action="store_true")
    stage.add_argument("--tempo", action="store_true")
    stage.add_argument("--reserve", action="store_true")
    cli.add_argument("--workers", type=int, default=16)
    main(**vars(cli.parse_args()))
