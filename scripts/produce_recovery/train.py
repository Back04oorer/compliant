"""Clipped PPO on a sampled contact curriculum, then on complete MuJoCo episodes."""

import multiprocessing as mp
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import episodes as env
from .episodes import p


def rollout(job):
    params, seed, mode, strength = job
    policy = p.Policy(params, np.random.default_rng(seed + 90000))
    r, _ = env.run(seed, mode, policy, strength)
    tr = policy.trace
    if tr:
        # Rewards come from the physical outcome. No target action labels.
        reward = 10.0 * r["good"] + 2.0 * r["arc"] + float(r["lift"] >= 0.07)
        if r["hit"] or r.get("estimated_peak", 1) >= 1:
            reward = -12.0
        elif r["status"] == "swing" and r["lift"] < 0.07:
            reward = -10.0
        elif r["status"] == "swing" and not r["good"]:
            reward = 1.0
        elif r["status"] == "veto" or r["status"] == "expired":
            reward = -8.0
        elif r["status"] == "no_target":
            reward = 0.0
        elif r["status"] != "swing":
            reward = -2.0
        for row, start, end in zip(tr, r["stamps"], r["stamps"][1:] + [r["steps"]]):
            row[4] = -0.009 * (end - start)
        tr[-1][4] += reward
    return tr, r["status"], int(r["good"]), int(bool(r["fresh"]))


def setup():
    global torch, nn
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(5486)
    net = nn.Sequential(nn.Linear(p.OBS, 64), nn.Tanh(), nn.Linear(64, 6))
    value = nn.Sequential(nn.Linear(p.OBS, 64), nn.Tanh(), nn.Linear(64, 1))
    return net, value


def weights(net):
    return {
        "w1": net[0].weight.detach().numpy().T.copy(),
        "b1": net[0].bias.detach().numpy().copy(),
        "w2": net[2].weight.detach().numpy().T.copy(),
        "b2": net[2].bias.detach().numpy().copy(),
    }


def update(net, value, opt, vopt, x, m, a, old, ret, entropy, epochs=5):
    with torch.no_grad():
        adv = ret - value(x).flatten()
        adv = (adv - adv.mean()) / adv.std().clamp(min=0.2)
    for _ in range(epochs):
        logp = torch.log_softmax(net(x).masked_fill(~m, -1e8), dim=1)
        lp = logp.gather(1, a[:, None]).flatten()
        ratio = (lp - old).exp()
        objective = torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2))
        loss = -objective.mean() + entropy * (logp.exp() * logp).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.75)
        opt.step()
        vl = (ret - value(x).flatten()).square().mean()
        vopt.zero_grad()
        vl.backward()
        vopt.step()


def curriculum():
    net, value = setup()
    opt = torch.optim.Adam(net.parameters(), lr=0.007)
    vopt = torch.optim.Adam(value.parameters(), lr=0.008)
    with np.load(p.OUT / "curriculum.npz") as data:
        X, M, ok, contact = [
            torch.from_numpy(data[k]) for k in ("x", "mask", "ok", "contact")
        ]
    n = 320
    # Each window is a measured slice of the simulator. A pressure step
    # advances to the next measurement; other options sample their endpoints.
    # Choices and log probabilities always come from the current actor.
    for k in range(200):
        ids = torch.randint(len(X), (n,))
        tick = torch.zeros(n, dtype=torch.long)
        live = torch.ones(n, dtype=torch.bool)
        buf = []
        with torch.no_grad():
            for j in range(24):
                x = X[ids, tick].clone()
                m = M[ids, tick]
                x[:, 16] = torch.clamp(x[:, 16] + torch.rand(n) * 0.9, max=2.8)
                logp = torch.log_softmax(net(x).masked_fill(~m, -1.0e8), dim=1)
                a = torch.multinomial(logp.exp(), 1).flatten()
                log = logp.gather(1, a[:, None]).flatten()
                swing = a == p.SWING
                done = swing | (a == p.PAUSE)
                good = ok[ids, tick] & contact[ids, tick]
                reward = torch.where(swing, torch.where(good, 10.0, -8.0), -0.12)
                reward[a == p.OPEN] = -0.5
                reward[a == p.LIFT] = -0.55
                reward[a == p.PICK] = -0.65
                reward[a == p.PAUSE] = -2.0
                if j == 23:
                    reward[~done] = -6.0
                buf.append((x, m, a, log, reward, live))
                live = live & ~done
                idx = tick + 1
                idx[tick == 9] = 9
                idx[tick == 21] = 21
                idx[tick == 10] = 0
                idx[a == p.OPEN] = 10
                idx[a == p.LIFT] = 11
                idx[a == p.PICK] = 12
                tick = torch.where(live, idx, 0)
                if not live.any():
                    break
            ret = torch.zeros(n)
            batches = []
            for x, m, a, log, reward, alive in reversed(buf):
                ret = (reward + 0.982 * ret) * alive
                batches.append((x[alive], m[alive], a[alive], log[alive], ret[alive]))
            if k % 25 == 0:
                print("curriculum", k, round(ret.mean().item(), 2), flush=True)
        update(net, value, opt, vopt, *[torch.cat(col) for col in zip(*batches)], 0.025)
    np.savez(p.OUT / "ppo_000.npz", **weights(net))
    torch.save(value.state_dict(), p.OUT / "value.pt")


def train(pool, epochs):
    net, value = setup()
    value.load_state_dict(torch.load(p.OUT / "value.pt", weights_only=True))
    params = p.load("ppo_000.npz")
    with torch.no_grad():
        for i, layer in enumerate((net[0], net[2]), 1):
            layer.weight.copy_(torch.tensor(params[f"w{i}"].T))
            layer.bias.copy_(torch.tensor(params[f"b{i}"]))
    opt = torch.optim.Adam(net.parameters(), lr=0.0018)
    vopt = torch.optim.Adam(value.parameters(), lr=0.004)
    modes = [
        "normal",
        "normal",
        "moved",
        "normal",
        "moved",
        "shift",
        "blocked",
        "double",
        "absent",
        "moved",
        "normal",
        "normal",
    ]
    rng = np.random.default_rng(20060)
    for k in range(1, epochs + 1):
        params = weights(net)
        jobs = [
            (
                params,
                2600000 + 48 * k + j,
                modes[(j + k) % len(modes)],
                float(rng.choice([0.0, 0.0, 0.3, 0.6, 1.0])),
            )
            for j in range(48)
        ]
        rows = list(pool.map(rollout, jobs))
        batch = []
        for trace, *_ in rows:
            ret = 0.0
            for x, m, a, lp, r in trace[::-1]:
                ret = r + 0.985 * ret
                batch.append((x, m, a, lp, ret))
        cols = [
            torch.as_tensor(np.asarray(col), dtype=d)
            for col, d in zip(
                zip(*batch),
                [torch.float32, torch.bool, torch.long, torch.float32, torch.float32],
            )
        ]
        update(net, value, opt, vopt, *cols, 0.016, epochs=4)
        if k % 5 == 0 or k == 1:
            print(
                "physics",
                k,
                Counter(r[1] for r in rows),
                sum(r[2] for r in rows),
                sum(r[3] for r in rows),
                flush=True,
            )
        if k % 10 == 0:
            np.savez(p.OUT / f"ppo_{k:03d}.npz", **weights(net))


if __name__ == "__main__":
    if sys.argv[1:] == ["warm"]:
        curriculum()
    else:
        with ProcessPoolExecutor(
            14, mp_context=mp.get_context("spawn"), initializer=env.init
        ) as pool:
            train(pool, 80)
