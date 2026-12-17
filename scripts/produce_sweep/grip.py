"""Binary option PPO with exact paired counterfactuals in each training batch."""

import argparse
import json

import numpy as np

from .bench import batch, old, pool, stats, suite
from .policy import OUT, load, pack


def value(r):
    if r["fault"]:
        return -50.0
    if not r["ok"]:
        return -10.0 - int(r["status"] in ("expired", "veto"))
    return (
        8.0
        + 1.35 * (0.6 - r["close"])
        + 0.9 * (2.3 - r["total"])
        - 4 * abs(r["distance"] - 0.65)
        - r["fraction"]
        - 3 * r["back"]
    )


def fit(workers=6, seed=90341, steps=48):
    import torch

    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    prior = load(OUT / "selected.npz")
    starts = old.base.logs() + old.latest()[0]
    gate = torch.nn.Parameter(torch.zeros(9))
    optimizer = torch.optim.Adam([gate], lr=0.066)
    hard = suite("edge")
    dev = old.cases(rng, 280, 63030000) + suite("latest") + hard
    xv = old.inputs(dev, starts)
    train_hard = old.cases(rng, 255, 63180000)

    # The two possible grip rollouts share the same sensor and physics seeds.
    # The learned throw is identical for either grip.
    def outcomes(ex, jobs, x):
        action = x @ prior
        both = np.vstack(
            (
                np.column_stack((action, -np.ones(len(x)))),
                np.column_stack((action, np.ones(len(x)))),
            )
        )
        rows = batch(ex, jobs + jobs, both)
        return rows[: len(x)], rows[len(x) :]

    log = []
    best = -np.inf
    with pool(workers) as ex:
        slow, fast = outcomes(ex, dev, xv)
        for i in range(steps + 1):
            if i % 4 == 0:
                w = gate.detach().numpy()
                early = xv @ w > 0
                rows = [b if g else a for a, b, g in zip(slow, fast, early)]
                st = stats(rows)
                problems = [
                    r["seed"] for r in rows if r["fault"] and r["fault"] != "unsettled"
                ]
                score = float(np.mean([value(r) for r in rows])) - 100 * len(problems)
                log.append(
                    {
                        "step": i,
                        "score": score,
                        "early": int(sum(early)),
                        "violations": problems,
                        "gate": w.tolist(),
                        **st,
                    }
                )
                print(
                    i,
                    st["ok"],
                    sum(early),
                    problems,
                    round(score, 4),
                    st["close"],
                    st["back"],
                    flush=True,
                )
                if score > best:
                    best = score
                    pack(OUT / "gated.npz", np.column_stack((prior, w)))
                (OUT / "grip.json").write_text(json.dumps(log, indent=2))
            if i == steps:
                break
            jobs = old.cases(rng, 22, 63450000 + 22 * i)
            jobs.extend(
                train_hard[j] for j in rng.choice(len(train_hard), 4, replace=False)
            )
            x = old.inputs(jobs, starts)
            left, right = outcomes(ex, jobs, x)
            rewards = torch.tensor(
                [[value(a), value(b)] for a, b in zip(left, right)], dtype=torch.float32
            )
            obs = torch.from_numpy(x)

            def prob(obs=obs):
                p = torch.sigmoid(obs @ gate)
                return torch.stack((1 - p, p), dim=1)

            before = prob().detach()
            baseline = (before * rewards).sum(1, keepdim=True)
            advantage = (rewards - baseline).clamp(-15, 15)
            # Sum the clipped surrogate over both categorical actions exactly.
            for _ in range(3):
                ratio = prob() / before
                gain = torch.minimum(
                    ratio * advantage, ratio.clamp(0.8, 1.2) * advantage
                )
                loss = -(before * gain).sum(1).mean() + 0.004 * gate.square().sum()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([gate], 1.0)
                optimizer.step()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=6)
    fit(**vars(cli.parse_args()))
