"""Paired PPO from a frozen lift. Sampling uses training seeds only."""

import argparse

import numpy as np

from . import bench
from .policy import DIM, OBS, OUT, PRE, load, save


def reward(r):
    if r["fault"] or max(r["guard"], r["speed"], r["torque"]) >= 1:
        return -75.0
    if not r["ok"] and not r["recontact"]:
        return -25.0
    velocity = r["launch"]
    return (
        15.0 * r["ok"]
        - 6 * r["recontact"]
        - min(8.0, 1500 * r["impulse"] + 0.19 * r["contact_ms"])
        - 12 * abs(r["distance"] - 0.65)
        - 7 * abs(velocity - 2.12)
        - 16 * abs(r["rise"] - 0.073)
        - 0.06 * min(60, r["bounces"])
        - 2 * r["drop"]
        - 1.6 * r["wrist"]
        - 0.016 * r["tip_jerk"]
        - 0.48 * r["turn"]
        - 24 * max(0, r["guard"] - 0.84)
        - 22 * max(0, r["torque"] - 0.81)
    )


def groups(rows):
    hits = []
    clean = []
    for i, r in enumerate(rows):
        if r["context"] is None or r["fault"]:
            continue
        if r["recontact"]:
            hits.append(i)
        elif r["ok"]:
            clean.append(i)
    return hits, clean


def fit(steps, workers, name, seed, early=False, carrot=False):
    import torch
    from torch.distributions import Normal

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scale = np.array(
        [0.54, 0.66, 0.66, 0.66, 0.4, 0.4, 0.34, 0.32, 0.45, 0.55, 0.46] + [0.27] * 7,
        np.float32,
    )
    data = bench.suite("learn")
    replay = bench.read("learn_r16d")
    assert [r["seed"] for r in replay] == [a[0][0] for a in data]
    hits, good = groups(replay)
    dev = bench.suite("dev")
    ref = bench.read("dev_r16d")
    if carrot:
        hits = [j for j in hits if replay[j]["name"] == "carrot"]
        good = [j for j in good if replay[j]["name"] == "carrot"]
        extra = bench.prior.b.cases(np.random.default_rng(109821), 780, 111300000)
        dev = [job for job in dev + bench.prepare(extra) if job[0][0] % 3 == 1]
    if early:
        scale = scale[:9]
        ref = bench.read("dev_r17")
        fixed = load(OUT / "r17.npz")
        compound = np.column_stack([fixed, np.zeros((OBS, PRE), np.float32)])
    w = torch.nn.Parameter(torch.zeros(len(scale), PRE if early else DIM))
    opt = torch.optim.Adam([w], lr=0.021)
    best = -1e9
    log = []
    with bench.pool(workers) as ex:
        for k in range(steps + 1):
            if k % 10 == 0 or k == steps:
                mat = w.detach().numpy() * scale[:, None]
                if early:
                    mat = np.column_stack(
                        [fixed, np.pad(mat, ((0, OBS - len(scale)), (0, 0)))]
                    )
                rows = (
                    ref if k == 0 and not carrot else bench.batch(ex, dev, weights=mat)
                )
                stats = bench.report(f"{name} {k}", rows)
                value = (
                    stats["ok"]
                    - 0.30 * stats["recontact"]
                    - 100 * len(stats["hard"])
                    - 4 * stats["impulse"]
                    - 150 * abs(stats["distance"] - 0.65)
                    - 150 * abs(stats["rise"] - 0.073)
                    - 0.10 * stats["tip_jerk"]
                )
                if carrot:
                    value = (
                        stats["ok"]
                        - 0.65 * stats["recontact"]
                        - 100 * len(stats["hard"])
                        - 27 * stats["impulse"]
                        - 110 * abs(stats["distance"] - 0.65)
                        - 110 * abs(stats["rise"] - 0.073)
                        - 0.17 * stats["tip_jerk"]
                    )
                stats.update(step=k, value=value)
                log.append(stats)
                bench.write(f"{name}_train", log)
                save(OUT / f"{name}_{k:03}.npz", mat)
                if value > best:
                    best = value
                    save(OUT / f"{name}.npz", mat)
                    bench.write(f"dev_{name}", rows)
            if k == steps:
                break
            # Paired draws include hard examples and previously clean throws.
            idx = np.r_[
                rng.choice(hits, 10, replace=False), rng.choice(good, 18, replace=False)
            ]
            if early:
                # Emphasize newly reacquired fruits in a separate draw.
                retry = [j for j in good if replay[j]["recoveries"]]
                idx[-8:] = rng.choice(retry, 8, replace=False)
            jobs = [data[j] for j in idx]
            x = np.asarray(
                [replay[j]["context"][: len(scale)] for j in idx], np.float32
            )
            obs = torch.from_numpy(x * scale)
            state = obs.repeat(2, 1)
            sigma = 0.27 - 0.16 * k / steps
            with torch.no_grad():
                mu = obs @ w
                noise = torch.randn_like(mu) * sigma
                sample = torch.cat([mu + noise, mu - noise])
                before = Normal(state @ w, sigma).log_prob(sample).sum(-1)
            rows = bench.batch(
                ex,
                jobs + jobs,
                actions=sample.numpy(),
                weights=compound if early else None,
            )
            for row, expected in zip(rows, np.tile(x, (2, 1)), strict=True):
                if not np.array_equal(row["before" if early else "context"], expected):
                    raise ValueError("swing prefix changed")
            reward_pair = torch.tensor(
                [reward(r) for r in rows], dtype=torch.float32
            ).view(2, -1)
            delta = (reward_pair - reward_pair.mean(0)).clamp(-5, 5)
            adv = (delta / delta.std().clamp(min=0.5)).flatten()
            for _ in range(5):
                lr = Normal(state @ w, sigma).log_prob(sample).sum(-1) - before
                ratio = lr.exp()
                if (ratio - 1 - lr).mean().item() > 0.044:
                    break
                loss = (
                    -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
                    + 0.015 * w.square().mean()
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([w], 1.0)
                opt.step()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--seed", type=int, default=17062)
    p.add_argument("--name", default="r17")
    p.add_argument("--early", action="store_true")
    p.add_argument("--carrot", action="store_true")
    fit(**vars(p.parse_args()))
