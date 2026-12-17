"""Paired continuous PPO. Learn rotation refinement, approach and contact corrections."""

import argparse
import json

import numpy as np
import torch
from torch.distributions import Normal

from .policy import (
    CENTER,
    NAMES,
    OUT,
    Network,
    augment,
    features,
    margin_input,
    residual_input,
)
from .rollout import pool, random_pose, run


def dataset(net, rng, n, dev, margin=False):
    seeds = rng.integers(
        23600000 if dev else 24200000, 24000000 if dev else 25800000, n
    )
    poses = random_pose(rng, n, 0.28)
    # Dense coverage at both reach boundaries, including exact corner placements.
    m = n // 2
    poses[:m, 0] = CENTER[0] + rng.choice([-0.15, -0.15, 0.15], m) * rng.uniform(
        0.88, 1, m
    )
    poses[: m // 2, 0] = CENTER[0] - 0.15
    poses[: m // 4, 1] = CENTER[1] + rng.choice([-0.15, 0.15], m // 4)
    if margin:
        poses[: m // 2, 1] = CENTER[1] + rng.choice([-0.15, 0.15], m // 2)
        poses[: m // 2, 2] = rng.choice([-1.0, 1.0], m // 2) * rng.uniform(
            0.95, 2.17, m // 2
        )
    dr = rng.choice([0.0, 0.06, 0.18, 0.32], n)
    obs = [features(p[:2], p[2], NAMES[k % 3]) for k, p in zip(seeds, poses)]
    actions = [net(x) for x in obs]
    encode = margin_input if margin else residual_input
    x = torch.tensor(np.stack([encode(f, a) for f, a in zip(obs, actions)]))
    return list(zip(seeds, poses, actions, dr)), x


def evaluate(workers, jobs, raw, margin):
    actual = [(k, p, augment(a, d), s) for (k, p, a, s), d in zip(jobs, raw)]
    if margin:
        from functools import partial

        results = list(workers.map(partial(run, diagnostics=True), actual))
        scores = np.array([r[0] for r in results])
        for i, (_, status, speed, reserve) in enumerate(results):
            scores[i, 0] -= (
                9 * (status in ("collision", "speed", "position", "torque"))
                + 2 * scores[i, 3]
                + 0.7 * max(0, 1 - reserve / 0.023)
                + 0.2 * speed
            )
        return scores
    return np.array(list(workers.map(run, actual)))


def main(margin=False):
    torch.set_num_threads(1)
    torch.manual_seed(99304)
    rng = np.random.default_rng(99304)
    net = Network(OUT / "selected.npz")
    tag = "margin" if margin else "fine"
    valid, xv = dataset(net, rng, 288, True, margin)
    coef = torch.nn.Parameter(torch.zeros(xv.shape[1], 6))
    opt = torch.optim.Adam([coef], lr=0.004 if margin else 0.006)
    best = -np.inf
    log = []
    with pool(12 if margin else 16) as workers:
        steps = 64 if margin else 96
        for it in range(steps + 1):
            if it % 16 == 0:
                v = evaluate(workers, valid, (xv @ coef).detach().numpy(), margin)
                metric = float(v[:, 0].mean() + v[:, 1].mean() - 0.85 * v[:, 3].mean())
                log.append(
                    {
                        "step": it,
                        "metric": metric,
                        "ok": int(v[:, 1].sum()),
                        "lift": int(v[:, 2].sum()),
                        "stopped": int(v[:, 3].sum()),
                        "boundary_ok": int(v[:144, 1].sum()),
                    }
                )
                print("dev", log[-1], flush=True)
                params = {("margin" if margin else "residual"): coef.detach().numpy()}
                if metric > best:
                    best = metric
                    np.savez(OUT / f"{tag}.npz", **net.w, **params)
                (OUT / f"{tag}.json").write_text(json.dumps(log, indent=2))
                np.savez(OUT / f"{tag}_{it:03d}.npz", **net.w, **params)
            if it == steps:
                break
            jobs, x = dataset(net, rng, 48, False, margin)
            sigma = (
                (0.135 - 0.073 * it / steps) if margin else 0.225 - 0.125 * it / steps
            )
            with torch.no_grad():
                mean = x @ coef
                d = torch.randn_like(mean) * sigma
                samples = torch.cat([mean + d, mean - d])
                old = Normal(mean.repeat(2, 1), sigma).log_prob(samples).sum(1)
            score = evaluate(workers, jobs + jobs, samples.numpy(), margin)
            rew = torch.tensor(score[:, 0], dtype=torch.float32).view(2, -1)
            adv = (rew - rew.mean(0)).reshape(-1)
            adv = adv / adv.std().clamp(min=0.35)
            for _ in range(4):
                logp = Normal((x @ coef).repeat(2, 1), sigma).log_prob(samples).sum(1)
                ratio = (logp - old).exp()
                loss = (
                    -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                    + 0.025 * ((x @ coef) ** 2).mean()
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([coef], 1.0)
                opt.step()
                if ((ratio - 1) - (logp - old)).mean().item() > 0.028:
                    break
            if it % 8 == 0:
                print(it, score[:, :4].mean(0).round(2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--margin", action="store_true")
    main(parser.parse_args().margin)
