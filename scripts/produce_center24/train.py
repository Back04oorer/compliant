"""On-policy paired PPO. All costs below are simulator training signals only."""

import argparse

import numpy as np

from scripts.produce_coast22.policy import SHAPE, features
from scripts.produce_wrist.policy import NAMES

from . import bench as b


def score(row, arc=False):
    r, *future = row if isinstance(row, list) else [row]
    if r["hard"]:
        return -80.0
    m = r["post"]
    if not m:
        return -45.0
    z = m["stop"][2]
    value = (
        10.0 * r["ok"]
        - 6.0 * r["recontact"]
        - 20 * m["offset"]
        - 8 * m["expected"]
        - 22 * max(0, z - 0.43)
        - 45 * max(0, 0.33 - z)
        - 12 * m["travel"]
        - 40 * m["blocked"]
        - 0.055 * m["brake"]
        - 0.002 * m["jerk"]
        - 0.001 * m["joint_jerk"]
        - 3 * max(0, 0.17 - m["dip"])
        - 4 * m["slow"]
        - 1.3 * m["endq"]
        - 4 * m["end"]
        - 14 * max(0, 0.02 - r["margin"])
    )
    if future or arc:
        # At equal travel favour a flowing turn over sharp braking or a pause.
        value -= (
            0.24 * max(0, m["brake"] - 14.0)
            + 0.009 * m["jerk"]
            + 5.0 * max(0, 0.19 - m["dip"])
            + 12.0 * m["slow"]
            + 0.055 * r["tipjerk"]
        )
    if arc:
        value -= (
            0.27 * max(0, m["brake"] - 14.0)
            + 0.19 * max(0, m["accel"] - 16.0)
            + 12.0 * m["offset"]
            + 5.0 * m["expected"]
            + 10.0 * m["slow"]
        )
    if future:
        q = future[0]
        if q["hard"]:
            return -80.0
        value += 1.6 * q["ok"] - 0.4 * q["retries"]
        if q["timing"] and q["approach"] is not None:
            value -= 12 * q["approach"] + 0.003 * q["timing"]["pick"]
            if arc:
                value -= 14 * (m["travel"] + q["approach"]) + 0.15 * r["tipjerk"]
        else:
            value -= 55.0 if arc else 20.0
    return value


def report(rows):
    seq = [r if isinstance(r, list) else [r] for r in rows]
    stops = [a[0]["post"] for a in seq if a[0]["ok"]]
    keys = ("offset", "expected", "travel", "brake", "jerk", "slow", "blocked", "endq")
    print(
        "ok",
        len(stops),
        "both",
        sum(len(a) == 2 and a[1]["ok"] for a in seq),
        "hard",
        sum(r["hard"] for a in seq for r in a),
        np.round(np.mean([m["stop"] for m in stops], axis=0), 3),
        *[round(float(np.mean([m[k] for m in stops])), 4) for k in keys],
        flush=True,
    )


def learn(refine=False, workers=11, arc=False):
    import torch
    from torch.distributions import Normal

    torch.set_num_threads(1)
    torch.manual_seed(
        2484 if arc and refine else 2483 if arc else 2482 if refine else 2481
    )
    if arc and refine:
        steps, n, step = 36, 9, 12
        train = b.pairs(steps * n, 234981, 344100000)
        dev = b.pairs(75, 123222, 336900000)
        start = np.load(b.OUT / "arc.npz")["w"]
        prefix = "joint"
    elif arc:
        steps, n, step = 64, 9, 16
        train = b.d.b.prepare(b.d.b.sample(steps * n, 459332, 338100000))
        dev = b.d.b.prepare(b.d.b.sample(60, 123210, 335100000))
        start = np.load(b.OUT / "warm.npz")["w"]
        prefix = "arc"
    elif refine:
        steps, n, step = 48, 9, 12
        train = b.pairs(steps * n, 245891, 336000000)
        dev = b.pairs(75, 123222, 336900000)
        start = np.load(b.OUT / "warm.npz")["w"]
        prefix = "pair"
    else:
        steps, n, step = 84, 12, 14
        train = b.d.b.prepare(b.d.b.sample(steps * n, 123832, 334200000))
        dev = b.d.b.prepare(b.d.b.sample(60, 123210, 335100000))
        start = b.BASE
        prefix = "warm"
    obs = []
    for task in train:
        seed, pose, *_ = (task[0] if refine else task)[0]
        obs.append(features(pose, NAMES[seed % 3]))
    feat = torch.from_numpy(np.array(obs))
    w = torch.nn.Parameter(torch.from_numpy(start.copy()))
    optim = torch.optim.Adam([w], lr=0.041 if refine or arc else 0.066)
    best = -np.inf
    with b.d.b.pool(workers, "train") as ex:
        for i in range(steps + 1):
            mat = w.detach().numpy().copy()
            if i % step == 0:
                rows = b.batch(ex, dev, mat)
                rank = np.mean([score(r, arc) for r in rows])
                print(prefix, i, round(float(rank), 4), end=" ")
                report(rows)
                np.savez(b.OUT / f"{prefix}{i}.npz", w=mat, epoch=i)
                if rank > best:
                    np.savez(b.OUT / f"{prefix}.npz", w=mat, epoch=i)
                    best = rank
                if i == steps:
                    break
            sl = slice(i * n, (i + 1) * n)
            x = feat[sl].repeat(2, 1)
            sigma = (
                (0.30 - 0.17 * i / steps)
                if refine or arc
                else (0.46 - 0.24 * i / steps)
            )
            with torch.no_grad():
                mu = x @ w
                noise = torch.randn(n, SHAPE[1]) * sigma
                z = mu + torch.cat([noise, -noise])
                old = Normal(mu, sigma).log_prob(z).sum(-1)
            rows = b.batch(ex, train[sl] * 2, mat, z.numpy())
            vals = torch.tensor(
                [score(r, arc) for r in rows], dtype=torch.float32
            ).view(2, n)
            adv = (vals - vals.mean(0)).clamp(-1.4, 1.4).flatten()
            adv /= adv.std().clamp_min(0.06)
            for _ in range(4):
                log = Normal(x @ w, sigma).log_prob(z).sum(-1) - old
                ratio = log.exp()
                if (ratio - 1 - log).mean().item() > 0.045:
                    break
                loss = (
                    -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                    + 0.035 * w.square().mean()
                )
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([w], 1.0)
                optim.step()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--arc", action="store_true")
    parser.add_argument("--workers", type=int, default=11)
    args = parser.parse_args()
    learn(args.refine, args.workers, args.arc)
