"""Fit a context-only pickup option on paired full-physics rewards."""

import numpy as np
import torch

from .audit import read, suite, write
from .bench import inputs
from .policy import OUT, SCALE, load, project, save


def paired(groups):
    jobs = [j for g in groups for j in suite(g)]
    rows = [
        [r for g in groups for r in read(f"{g}_{m}")] for m in ("stroke", "combined")
    ]
    for rr in rows:
        if [r["seed"] for r in rr] != [j[0] for j in jobs]:
            raise ValueError("seed mismatch")
    data = np.array(
        [
            [
                [
                    r["ok"],
                    r["idle"],
                    r["close"],
                    r["total"],
                    r["hang"],
                    r["notch"],
                    r["retry"],
                    r["status"] == "veto",
                    r["fault"] not in ("", "unsettled"),
                    r["recontact"],
                    r["guard"],
                ]
                for r in rr
            ]
            for rr in rows
        ],
        np.float32,
    )
    return inputs(jobs), data.transpose(1, 0, 2)


def reward(data, price):
    ok, idle, close, total, hang, notch, retry, veto, hard, hit, check = data.transpose(
        2, 0, 1
    )
    return (
        price * ok
        + ok
        * (
            3 * (0.4 - idle)
            + 2 * (0.6 - close)
            + 1.1 * (2.2 - total)
            + 2.2 * (0.5 - notch)
            + 3 * (0.06 - hang)
        )
        - 1.1 * retry
        - 2 * veto
        - 80 * hard
        - 0.5 * hit
        - 12 * np.maximum(0, check - 0.88)
    )


def fit():
    torch.set_num_threads(1)
    x, y = paired(["random", "shake"])
    xv, val = paired(["latest", "history", "dev"])
    branch = load(OUT / "combined.npz")
    log = []
    best = -np.inf
    for price in (12.0, 22.0, 35.0):
        rng = np.random.default_rng(9327)
        obs = torch.from_numpy(x * SCALE)
        returns = torch.from_numpy(reward(y, price))
        w = torch.nn.Parameter(torch.zeros((len(SCALE), len(SCALE))))
        opt = torch.optim.Adam([w], lr=0.052)
        for i in range(121):
            if i % 4 == 0:
                raw = w.detach().numpy() * SCALE[:, None] * SCALE
                full = np.column_stack((branch, raw))
                sel = (project(xv, full)[:, -1] > 0).astype(int)
                result = val[np.arange(len(xv)), sel]
                good = result[:, 0] > 0
                value = float(
                    reward(result[:, None, :], 21).mean() - 100 * result[:, 8].sum()
                )
                item = {
                    "step": i,
                    "price": price,
                    "value": value,
                    "quick": int(sel.sum()),
                    "ok": int(good.sum()),
                    "n": len(result),
                    "time": float(result[good, 3].mean()),
                    "close": float(result[good, 2].mean()),
                    "hard": int(result[:, 8].sum()),
                }
                log.append(item)
                if value > best:
                    best = value
                    save(OUT / "r15.npz", full)
                    print(item, flush=True)
            if i == 120:
                break
            idx = rng.choice(len(obs), 320, replace=False)
            a = obs[idx]

            def distribution(a=a, w=w):
                p = torch.sigmoid(((a @ w) * a).sum(-1))
                return torch.stack([1 - p, p], 1).clamp_min(1.0e-6)

            before = distribution().detach()
            adv = returns[idx] - (returns[idx] * before).sum(-1, keepdim=True)
            for _ in range(4):
                ratio = distribution() / before
                loss = (
                    -(before * torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv))
                    .sum(-1)
                    .mean()
                    + 0.006 * w.square().mean()
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([w], 1.0)
                opt.step()
    write("choose", log)


if __name__ == "__main__":
    fit()
