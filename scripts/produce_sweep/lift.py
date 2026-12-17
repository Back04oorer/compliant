"""Fine-tune only the PPO lift decision logits on early-grip rollouts."""

import json

import numpy as np

from .bench import batch, old, pool, stats, suite
from .policy import OUT, load, pack


def score(r):
    if r["fault"]:
        return -35.0
    if r["status"] == "veto":
        return -19.0
    if not r["ok"]:
        return -3.0
    return (
        6.0
        - 3.0 * r["close"]
        - 1.3 * r["idle"]
        - 2 * abs(r["distance"] - 0.65)
        - 0.7 * r["total"]
    )


def fit(steps=32, workers=14):
    import torch
    from torch.distributions import Normal

    torch.manual_seed(73052)
    torch.set_num_threads(1)
    rng = np.random.default_rng(46702)
    frozen = load(OUT / "r14b.npz")
    starts = old.base.logs() + old.latest()[0]
    risky = []
    for group in ("grid", "random", "shake"):
        cases = suite(group)
        rows = json.loads((OUT / f"{group}_r14b.json").read_text())
        risky.extend(
            j for j, r in zip(cases, rows) if r["early"] and r["status"] == "veto"
        )
    rng.shuffle(risky)

    def early(n, offset):
        many = old.cases(rng, 5 * n, offset)
        return [
            j for j, x in zip(many, old.inputs(many, starts) @ frozen) if x[-1] > 0
        ][:n]

    dev = early(208, 67002000) + suite("edge") + suite("latest") + risky[:5]
    xd = old.inputs(dev, starts)
    p = torch.nn.Parameter(torch.from_numpy(frozen[:, 3:7].copy()))
    opt = torch.optim.Adam([p], lr=0.039)
    log = []
    best = -np.inf
    with pool(workers) as ex:
        for i in range(steps + 1):
            if i % 8 == 0:
                w = frozen.copy()
                w[:, 3:7] = p.detach().numpy()
                rows = batch(ex, dev, xd @ w)
                value = float(np.mean(list(map(score, rows)))) - 100 * sum(
                    bool(r["fault"]) and r["fault"] != "unsettled" for r in rows
                )
                veto = sum(r["status"] == "veto" for r in rows)
                st = stats(rows)
                log.append({"step": i, "score": value, "veto": veto, **st})
                print(
                    i,
                    round(value, 3),
                    st["ok"],
                    veto,
                    st["close"],
                    st["idle"],
                    st["faults"],
                    flush=True,
                )
                (OUT / "lift.json").write_text(json.dumps(log, indent=2))
                if value > best:
                    pack(OUT / "r14c.npz", w)
                    best = value
            if i == steps:
                return
            jobs = early(24, 67200000 + i * 200) + [
                risky[rng.integers(5, len(risky))] for _ in range(4)
            ]
            x = old.inputs(jobs, starts)
            obs = torch.from_numpy(x)
            xx = obs.repeat(2, 1)
            sigma = 0.31 - 0.17 * i / steps
            with torch.no_grad():
                mu = obs @ p
                noise = torch.randn_like(mu) * sigma
                action = torch.cat((mu + noise, mu - noise))
                before = Normal(xx @ p, sigma).log_prob(action).sum(-1)
            drive = xx.numpy() @ frozen
            drive[:, 3:7] = action.numpy()
            rows = batch(ex, jobs + jobs, drive)
            ret = torch.tensor([score(r) for r in rows], dtype=torch.float32).view(
                2, -1
            )
            adv = (ret - ret.mean(0)).clamp(-2.0, 2.0).flatten()
            adv = adv / adv.std().clamp(min=0.25)
            for _ in range(4):
                logp = Normal(xx @ p, sigma).log_prob(action).sum(-1) - before
                ratio = logp.exp()
                if (ratio - 1 - logp).mean().item() > 0.035:
                    break
                loss = (
                    -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
                    + 0.01 * p.square().mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()


if __name__ == "__main__":
    fit()
