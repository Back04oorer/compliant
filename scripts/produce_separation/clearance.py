"""Fit a transverse feedback term on independent natural re-grasps."""

import numpy as np

from . import bench, train
from .policy import OUT, SPAN, load, save

# Normalize clearance by elapsed time. Use bounded rewards so distance after
# contact, early ejection or a long throw cannot substitute for a clean throw.
GAPS = np.asarray([6, 10, 15, 22, 32, 45, 60]) * 0.026


def reward(row):
    if not (row["ok"] or row["recontact"]) or row["fault"]:
        return -35.0
    gap = np.clip(np.asarray(row["clearance"]) / GAPS[: len(row["clearance"])], -1, 1.4)
    return (
        0.38 * train.reward(row)
        + 1.2 * gap.sum()
        - 0.25 * min(8, row["bounces"])
        - 4 * abs(row["rise"] - 0.073)
    )


def fit(steps=48, workers=15, seed=17520):
    import torch
    from torch.distributions import Normal

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = load(OUT / "r17c.npz")
    combined = np.pad(w, ((0, 0), (0, 0), (0, SPAN)))
    cases = {job[0][0]: job for job in bench.suite("pickup")}
    rows = [r for r in bench.read("pickup_r17c") if r["context"] and not r["fault"]]
    study = [r for r in rows if r["seed"] < 116106000]
    development = [cases[r["seed"]] for r in rows if r["seed"] >= 116106000]
    if not development:
        raise RuntimeError("incomplete pickup bank")
    learn = bench.suite("learn")
    dev = bench.suite("dev")
    scale = np.asarray(
        [0.32, 0.48, 0.48, 0.48, 0.20, 0.20, 0.64, 0.32, 0.26, 0.45, 0.35] + [0.18] * 7,
        np.float32,
    )
    net = torch.nn.Parameter(torch.zeros(len(scale), SPAN))
    opt = torch.optim.Adam([net], lr=0.030)
    best = -np.inf
    history = []
    with bench.pool(workers) as ex:
        # The previous training and development cases augment the new split.
        extra = [
            j
            for r, j in zip(bench.read("learn_r16d"), learn, strict=True)
            if r["recoveries"] and r["context"] and not r["fault"]
        ]
        extra_rows = bench.batch(ex, extra, weights=w)
        cases.update({j[0][0]: j for j in extra})
        study += [r for r in extra_rows if r["context"] is not None and not r["fault"]]
        n = len(development)
        development += [
            j
            for r, j in zip(bench.read("dev_r16d"), dev, strict=True)
            if r["recoveries"] and r["context"] and not r["fault"]
        ]
        print(
            "train / natural dev / full dev",
            len(study),
            n,
            len(development),
            flush=True,
        )
        pool = [cases[r["seed"]] for r in study]
        hit, good = train.groups(study)
        for k in range(steps + 1):
            if k % 8 == 0 or k == steps:
                combined[:, :, -SPAN:] = net.detach().numpy() * scale[:, None]
                out = bench.batch(ex, development, weights=combined, record="clearance")
                s = bench.report(f"r17d {k}", out)
                natural = bench.report("natural", out[:n])
                value = (
                    s["ok"]
                    + natural["ok"]
                    - 0.65 * (s["recontact"] + natural["recontact"])
                    - 100 * len(s["hard"])
                    - 65 * (s["impulse"] + natural["impulse"])
                    - 140 * abs(s["distance"] - 0.65)
                    - 100 * abs(s["rise"] - 0.073)
                    - 0.12 * s["tip_jerk"]
                )
                history.append(
                    {"step": k, "value": value, "full": s, "natural": natural}
                )
                bench.write("r17d_train", history)
                save(OUT / f"r17d_{k:03}.npz", combined)
                if value > best:
                    best = value
                    save(OUT / "r17d.npz", combined)
                    bench.write("dev_r17d", out)
            if k == steps:
                break
            idx = np.r_[
                rng.choice(hit, 10, replace=False), rng.choice(good, 18, replace=False)
            ]
            jobs = [pool[j] for j in idx]
            x = np.asarray([study[j]["context"] for j in idx], np.float32)
            inputs = torch.from_numpy(x * scale)
            state = inputs.repeat(2, 1)
            sigma = 0.30 - 0.19 * k / steps
            with torch.no_grad():
                mu = inputs @ net
                noise = sigma * torch.randn_like(mu)
                action = torch.cat((mu + noise, mu - noise))
                before = Normal(state @ net, sigma).log_prob(action).sum(-1)
            out = bench.batch(
                ex,
                jobs + jobs,
                actions=action.numpy(),
                weights=combined,
                record="clearance",
            )
            if not np.array_equal([r["context"] for r in out], np.tile(x, (2, 1))):
                raise ValueError("earlier commands changed")
            scores = torch.tensor([reward(r) for r in out], dtype=torch.float32).view(
                2, -1
            )
            advantage = (scores - scores.mean(0)).flatten().clamp(-4, 4)
            advantage /= advantage.std().clamp(min=0.25)
            for _ in range(6):
                lr = Normal(state @ net, sigma).log_prob(action).sum(-1) - before
                ratio = lr.exp()
                if (ratio - 1 - lr).mean().item() > 0.04:
                    break
                loss = (
                    -torch.minimum(
                        advantage * ratio, advantage * ratio.clamp(0.8, 1.2)
                    ).mean()
                    + 0.012 * net.square().mean()
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([net], 1.0)
                opt.step()


if __name__ == "__main__":
    fit()
