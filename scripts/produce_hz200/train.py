"""Per-tick 8-D clipped PPO, full 5ms on-policy rollouts in MuJoCo."""

import numpy as np

from .audit import evaluate, summary
from .bench import base, pool, run
from .policy import AXES, SHAPE
from .records import OUT, write


def rewards(trace):
    row, _x, a, _mu, cmd, v, q, observed = trace
    # Training-only tracking reward. The policy never sees undelayed joints.
    delay = (q - observed) / 0.035
    acc = np.diff(v, axis=0, prepend=v[:1]) / 0.005
    delta = np.diff(cmd[:, :7], axis=0, prepend=cmd[:1, :7])
    curve = np.diff(delta, axis=0, prepend=delta[:1])
    hand = np.diff(cmd[:, 7], prepend=cmd[0, 7])
    jerk = np.diff(acc, axis=0, prepend=acc[:1])
    cost = (
        0.034 * np.mean(np.minimum((curve / 0.008) ** 2, 4), axis=1)
        + 0.009 * np.mean(np.minimum((jerk / 3) ** 2, 5), axis=1)
        + 0.004 * np.mean((acc / 15) ** 2, axis=1)
        + 0.004 * np.mean((v / 2.5) ** 4, axis=1)
        + 0.11 * np.mean((np.tanh(a[:, :7]) - 0.54 * delay) ** 2, axis=1)
        + 0.004 * (np.diff(hand, prepend=0) / 0.0008) ** 2
        + 0.001 * np.mean(a**2, axis=1)
    )
    r = -cost - 0.001
    r[-1] += (
        1.8
        if row["ok"]
        else (0.0 if row["mode"] == "absent" and row["status"] != "swing" else -1.4)
    )
    r[-1] -= 4.0 * row["hard"] + 0.7 * row["recontact"] + 0.15 * row["retries"]
    if row["ok"]:
        r[-1] -= 2.0 * abs(row["distance"] - 0.64) + 0.001 * row["jerk"]
    return r.astype("f")


def train(epochs=56, batch=20, refine=False):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(20031)
    rng = np.random.default_rng(20032)
    w = nn.Parameter(torch.zeros(SHAPE))
    axes = torch.tensor(AXES)
    critic = nn.Sequential(nn.Linear(8 * SHAPE[-1], 48), nn.Tanh(), nn.Linear(48, 1))
    act = torch.optim.Adam([w], lr=0.0025)
    val = torch.optim.Adam(critic.parameters(), lr=0.003)
    tasks = base.cases(epochs * batch, 34533, 208500000, 0.28)
    shifted = base.shifted(4336, 209500000, 4)
    dev = base.cases(95, 920, 205000000, 0.15) + base.shifted(272, 207000000)[:17]
    total = 0
    best = -1e9
    if refine:
        with torch.no_grad():
            w.copy_(torch.from_numpy(np.load(OUT / "r20.npz")["w"]))
        tasks = base.cases(epochs * batch, 4531, 220100000, 0.24)
        shifted = base.shifted(28936, 220200000, 4)
        act = torch.optim.Adam([w], lr=0.0018)
    prefix = "b_" if refine else ""
    metrics = []
    with pool() as ex:
        for it in range(1, epochs + 1):
            sigma = 0.121 - 0.041 * it / epochs
            pack = tasks[(it - 1) * batch : it * batch]
            pack[:4] = [shifted[i] for i in rng.choice(len(shifted), 4, replace=False)]
            params = w.detach().numpy().copy()
            if refine:
                sigma *= 0.78
                params = (0.78, params)
            traces = list(
                ex.map(
                    run,
                    [
                        (task, params, "mix", it * batch + i, sigma)
                        for i, task in enumerate(pack)
                    ],
                )
            )
            durations = [len(t[1]) for t in traces]
            total += sum(durations)
            x, a, old = [
                torch.from_numpy(np.concatenate(col))
                for col in list(zip(*traces, strict=True))[1:4]
            ]
            rew = [rewards(t) for t in traces]
            if refine:
                for r, t in zip(rew, traces, strict=True):
                    r[-1] -= float(t[0]["bridge_rejects"] > 0) * 3
            with torch.no_grad():
                prediction = critic(x.flatten(1)).squeeze(1)
                advantages = []
                for r, v in zip(rew, torch.split(prediction, durations), strict=True):
                    y = v.numpy()
                    delta = r + 0.996 * np.r_[y[1:], 0] - y
                    gae = np.empty_like(delta)
                    z = 0.0
                    for i in range(len(delta) - 1, -1, -1):
                        z = delta[i] + 0.996 * 0.962 * z
                        gae[i] = z
                    advantages.append(gae)
                adv = torch.tensor(np.concatenate(advantages), dtype=torch.float32)
                returns = adv + prediction
                scaled = (adv - adv.mean()).clamp(-0.16, 0.16)
                scaled /= scaled.std().clamp_min(0.01)
                init = ((x * w[axes]).sum(-1) - old).abs().max()
                assert init < 2e-5, init
            for _ in range(4):
                for idx in torch.randperm(len(x)).split(2048):
                    vloss = (
                        (critic(x[idx].flatten(1)).squeeze(1) - returns[idx])
                        .square()
                        .mean()
                    )
                    val.zero_grad()
                    vloss.backward()
                    val.step()
            for _ in range(5):
                mu = (x * w[axes]).sum(-1)
                log_ratio = ((a - old).square() - (a - mu).square()).sum(-1) / (
                    2 * sigma**2
                )
                ratio = log_ratio.exp()
                kl = (ratio - 1 - log_ratio).mean().item()
                if kl > 0.028:
                    break
                loss = (
                    -torch.minimum(
                        ratio * scaled, ratio.clamp(0.80, 1.20) * scaled
                    ).mean()
                    + 0.03 * w.square().mean()
                )
                act.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([w], 1.0)
                act.step()
            info = {
                "epoch": it,
                "total": total,
                "train_ok": sum(t[0]["ok"] for t in traces),
                "kl": kl,
                "loss": loss.item(),
            }
            if it % 4 == 0:
                print(
                    "ppo",
                    it,
                    total,
                    "train",
                    info["train_ok"],
                    "kl",
                    round(kl, 4),
                    flush=True,
                )
            if it % 14 == 0 or it == epochs:
                net = w.detach().numpy().copy()
                validation = evaluate(ex, dev, (0.78, net) if refine else net)
                s = summary(validation)
                info["dev"] = s
                score = (
                    s["ok"]
                    - 0.35 * s["contact"]
                    - 0.032 * s["jerk"]
                    - 0.15 * s["tipjerk"]
                    - 12 * abs(s["distance"] - 0.64)
                    - 3 * s["total"]
                    - 500 * (s["hard"] + s["absent_swing"])
                )
                if refine:
                    s["veto"] = sum(r["bridge_rejects"] > 0 for r in validation)
                    score -= 2 * s["veto"]
                print(it, "dev", round(score, 2), s, flush=True)
                np.savez(
                    OUT / f"{prefix}epoch_{it}.npz",
                    w=net,
                    hz=200,
                    epoch=it,
                    gain=0.78 if refine else 0.0,
                )
                if score > best:
                    best = score
                    np.savez(
                        OUT / ("r20b.npz" if refine else "r20.npz"),
                        w=net,
                        hz=200,
                        epoch=it,
                        gain=0.78 if refine else 0.0,
                    )
            metrics.append(info)
            write(prefix + "train", metrics)


if __name__ == "__main__":
    import sys

    train(refine="--refine" in sys.argv)
