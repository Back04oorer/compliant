"""Paired clipped PPO on proprioception, with separate shifted-item cases."""

import numpy as np
import torch
from torch.distributions import Normal

from . import bench
from .policy import DIM, OUT, SCALE


def reward(r):
    if r["fault"] or max(r["guard"], r["torque"], r["speed"]) >= 1:
        return -80.0
    if not r["ok"]:
        if r["mode"] == "absent" and r["status"] != "swing":
            return 0.0
        return -20.0
    return (
        24
        - 45 * r["extra"]
        - 1.9 * r["joint"]
        - 4.5 * r["pick"]
        - 10 * r["upward"]
        - 0.33 * r["variation"]
        - 0.011 * r["tip_jerk"]
        - 0.85 * r["rough"]
        - 3 * abs(r["distance"] - 0.64)
        - 24 * max(0, r["guard"] - 0.84)
        - 15 * r["retry_path"]
        - 1.8 * r["retry_s"]
        - 15 * r["retry_up"]
        - 2 * len(r["recoveries"])
    )


def refine_reward(r):
    return reward(r) - 9 * r["pick"] - 0.4 * r["variation"] - 4 * len(r["recoveries"])


def prior():
    old = np.load(OUT / "r19.npz")["directness"]
    # Initialize the second fit closer to the r18 gripper and high transfer.
    # The first two inputs are bias and the signed measured start height.
    mat = old.copy()
    mat[:, :2] *= 0.33
    mat[:, 2] *= 0.45
    mat[0, 2] -= 0.18
    mat[1, 2] -= 0.40
    mat[:, 3:12] *= 0.50
    mat[:, 12:14] *= 0.18
    mat[0, 14] -= 0.29
    return mat


def train(steps=72, n=20, refine=False):
    torch.set_num_threads(1)
    torch.manual_seed(1901)
    rng = np.random.default_rng(1902)
    jobs = bench.cases(n * steps, 912291, 141000000, 0.45)
    moved = bench.shifted(17024, 142200000, 5)
    dev = bench.cases(240, 61778, 143100000, 0.29) + bench.shifted(11378, 144600000)
    for k in range(steps):
        jobs[k * n : k * n + 5] = [
            moved[j] for j in rng.choice(len(moved), 5, replace=False)
        ]
    w = torch.nn.Parameter(torch.zeros(len(SCALE), DIM))
    scale = torch.from_numpy(SCALE[:, None])
    key = "b_" if refine else ""
    name = "r19b" if refine else "r19"
    score = refine_reward if refine else reward
    if refine:
        with torch.no_grad():
            w.copy_(torch.from_numpy(prior()) / scale)
        dev = bench.cases(360, 60194, 155100000, 0.16) + bench.shifted(51255, 155400000)
    opt = torch.optim.Adam([w], lr=0.014 if refine else 0.023)
    best = -1e9
    with bench.pool() as ex:
        if refine and (OUT / "train_obs.npy").exists():
            inputs = np.load(OUT / "train_obs.npy")
        else:
            reference = bench.batch(ex, jobs)
            bench.report("train_base", reference)
            inputs = np.array([r["input"] for r in reference], np.float32)
            np.save(OUT / "train_obs.npy", inputs)
        for i in range(steps + 1):
            if i % 12 == 0:
                mat = (scale * w).detach().numpy()
                rows = bench.batch(ex, dev, mat if i or refine else None)
                s = bench.report(f"{key}dev_{i}", rows)
                bench.report(f"{key}low_{i}", [r for r in rows if r["low"]])
                value = (
                    np.mean([score(r) for r in rows if r["ok"]])
                    + (0.29 if refine else 0.14) * s["ok"]
                    - 0.06 * s["recontact"]
                    - 100 * (len(s["hard"]) + s["absent_swing"])
                    - 5 * s["retry_path"]
                )
                np.savez(OUT / f"{key}epoch_{i}.npz", directness=mat)
                if value > best:
                    best = value
                    np.savez(OUT / f"{name}.npz", directness=mat)
                if i == steps:
                    break
            sl = slice(i * n, (i + 1) * n)
            cases = jobs[sl]
            state = torch.tensor(inputs[sl]).repeat(2, 1)
            sigma = (0.145 - 0.083 * i / steps) if refine else 0.21 - 0.123 * i / steps
            with torch.no_grad():
                mu = state[:n] @ (scale * w)
                noise = torch.randn_like(mu) * sigma
                sample = torch.cat((mu + noise, mu - noise))
                old = Normal(state @ (scale * w), sigma).log_prob(sample).sum(-1)
            batch = bench.batch(ex, cases + cases, actions=sample.numpy())
            np.testing.assert_allclose(
                state.numpy(), [r["input"] for r in batch], atol=1e-5
            )
            scores = torch.tensor([score(r) for r in batch], dtype=torch.float32).view(
                2, -1
            )
            bound = 5.0 if refine else 2.0
            adv = (scores - scores.mean(0)).clamp(-bound, bound).flatten()
            adv /= adv.std().clamp_min(0.25)
            for _ in range(5):
                lr = Normal(state @ (scale * w), sigma).log_prob(sample).sum(-1) - old
                ratio = lr.exp()
                if (ratio - 1 - lr).mean().item() > 0.047:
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
