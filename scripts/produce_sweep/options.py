"""PPO on exact paired grip outcomes. Reuse only identical full physics rollouts."""

import argparse
import json

import numpy as np

from .bench import inputs, suite
from .evaluate import GROUPS, report
from .policy import OUT, load, pack


def paired(group):
    jobs = suite(group)
    slow, fast = [
        json.loads((OUT / f"{group}_{m}.json").read_text()) for m in ("late", "r14")
    ]
    for a, b, j in zip(slow, fast, jobs, strict=True):
        if a["seed"] != j[0] or b["seed"] != j[0]:
            raise ValueError("incompatible paired rollouts")
    return inputs(jobs), slow, fast


def merge(head, group):
    x, a, b = paired(group)
    arm = x @ load(OUT / "selected.npz")
    chosen = x @ head
    # Check bitwise identity of all feedback actions for both branches.
    np.testing.assert_array_equal(chosen[:, :-1], arm)
    np.testing.assert_array_equal((x @ load(OUT / "late.npz"))[:, :-1], arm)
    rows = [
        dict(y if use else z, early=int(use))
        for z, y, use in zip(a, b, chosen[:, -1] > 0)
    ]
    (OUT / f"{group}_r14b.json").write_text(json.dumps(rows, allow_nan=False))
    return rows


def outcomes(groups):
    rows = [paired(g) for g in groups]
    x = np.vstack([v[0] for v in rows])
    options = []
    for col in [1, 2]:
        records = [r for v in rows for r in v[col]]
        options.append(
            [
                [
                    r["ok"],
                    r["close"],
                    r["idle"],
                    r["total"],
                    float(r["fault"] not in ("", "unsettled")),
                    r["status"] == "veto",
                    r["recontact"],
                ]
                for r in records
            ]
        )
    return x, np.array(options, dtype=np.float32).transpose(1, 0, 2)


def gain(y, success):
    ok, close, idle, total, fault, veto, recontact = y.transpose(2, 0, 1)
    return (
        success * ok
        + ok * (1.75 * (0.64 - close) + 1.5 * (0.43 - idle) + 0.8 * (2.2 - total))
        - 60 * fault
        - 0.4 * veto
        - 0.3 * recontact
    )


def fit():
    import torch

    torch.set_num_threads(1)
    # Grid and training-clock random cases drive optimization. Reserve
    # holdout, blind and release_test for reporting only.
    x, y = outcomes(["grid", "random", "shake"])
    xv, val = outcomes(["edge", "latest", "new"])
    scale = np.array([0.5, 3, 3, 4, 4, 2, 2, 2, 2], np.float32)
    X = torch.from_numpy(x * scale)
    base = load(OUT / "selected.npz")
    log = []
    best = -np.inf
    for price in [6.0, 10.0, 16.0]:
        rng = np.random.default_rng(65274)
        values = torch.from_numpy(gain(y, price))
        z = torch.nn.Parameter(torch.zeros(9))
        optimizer = torch.optim.Adam([z], lr=0.052)
        for step in range(121):
            if step % 4 == 0:
                w = z.detach().numpy() * scale
                choose = (xv @ w > 0).astype(int)
                r = val[np.arange(len(val)), choose]
                good = r[:, 0] > 0
                cost = float(r[:, 4].sum())
                score = float(gain(r[:, None, :], 15).mean()) - cost * 100
                item = {
                    "price": price,
                    "step": step,
                    "score": score,
                    "early": int(choose.sum()),
                    "successes": int(good.sum()),
                    "close": float(r[good, 1].mean()),
                    "faults": cost,
                    "gate": w.tolist(),
                }
                log.append(item)
                if score > best:
                    best = score
                    pack(OUT / "r14b.npz", np.column_stack((base, w)))
                    print(
                        price,
                        step,
                        round(score, 3),
                        item["early"],
                        item["successes"],
                        round(item["close"], 3),
                        cost,
                    )
            if step == 120:
                break
            j = rng.choice(len(x), 256, replace=False)
            obs = X[j]

            def prob(obs=obs, z=z):
                p = torch.sigmoid(obs @ z)
                return torch.stack((1 - p, p), dim=1).clamp_min(1.0e-6)

            old = prob().detach()
            advantage = values[j] - (old * values[j]).sum(1, keepdim=True)
            for _ in range(4):
                ratio = prob() / old
                loss = (
                    -(
                        old
                        * torch.minimum(
                            ratio * advantage, ratio.clamp(0.8, 1.2) * advantage
                        )
                    )
                    .sum(1)
                    .mean()
                    + 0.003 * z.square().sum()
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([z], 1.0)
                optimizer.step()
    (OUT / "options.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--fit", action="store_true")
    cli.add_argument("--merge", action="store_true")
    args = cli.parse_args()
    if args.fit:
        fit()
    if args.merge:
        head = load(OUT / "r14b.npz")
        for group in GROUPS:
            merge(head, group)
        report([*GROUPS, "audit"], "r14b")
