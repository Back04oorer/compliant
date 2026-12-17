"""PPO with a categorical rotation and three continuous grasp offsets.

Fit a short warm-up simulator to exploratory MuJoCo returns. Follow with
on-policy full physics rollouts. Select checkpoints on separate physics seeds.
"""

import json

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal

from .policy import ANGLES, NAMES, OUT, candidates, features
from .rollout import pool, random_pose, run


def encode(seeds, poses):
    return torch.from_numpy(
        candidates(
            np.array(
                [features(p[:2], p[2], NAMES[k % 3]) for k, p in zip(seeds, poses)]
            )
        )
    )


def model(inputs, outputs):
    return nn.Sequential(
        nn.Linear(inputs, 48),
        nn.Tanh(),
        nn.Linear(48, 32),
        nn.Tanh(),
        nn.Linear(32, outputs),
    )


def save(net, file):
    np.savez(
        file,
        **{
            k + str(i): getattr(layer, att).detach().numpy().T.copy()
            for i, layer in enumerate(net[::2])
            for k, att in (("w", "weight"), ("b", "bias"))
        },
    )


def emulator():
    data = np.load(OUT / "explore.npy")
    k = data[:, 0].astype(int)
    x = encode(k, data[:, 1:4])
    act = np.argmin(abs(data[:, 4, None] - ANGLES), axis=1)
    obs = x[torch.arange(len(x)), act]
    reward = torch.tensor(data[:, 9], dtype=torch.float32)
    # Marginalise grip offset and dynamics variation in the warm-up.
    net = model(x.shape[-1], 1)
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    for _ in range(450):
        j = torch.randint(0, len(k), (192,))
        loss = nn.functional.smooth_l1_loss(net(obs[j])[:, 0], reward[j])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def act(net, x, sigma, idx=None, offset=None, greedy=False):
    z = net(x)
    dist = Categorical(logits=z[:, :, 0])
    if idx is None:
        idx = z[:, :, 0].argmax(1) if greedy else dist.sample()
    mean = z[torch.arange(len(x)), idx, 1:]
    normal = Normal(mean, sigma)
    if offset is None:
        offset = mean if greedy else normal.sample()
    logp = dist.log_prob(idx)
    if sigma < 1:
        logp = logp + normal.log_prob(offset).sum(1)
    return idx, offset, logp, dist.entropy()


def update(net, opt, x, chosen, reward, groups, sigma, entropy):
    idx, offset, old, _ = chosen
    rew = reward.view(-1, groups)
    adv = (rew - rew.mean(1, keepdims=True)).ravel()
    adv = adv / adv.std().clamp(min=0.35)
    for _ in range(4):
        _, _, logp, h = act(net, x, sigma, idx, offset)
        ratio = (logp - old).exp()
        obj = torch.minimum(ratio * adv, ratio.clamp(0.81, 1.19) * adv)
        loss = -obj.mean() - entropy * h.mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.65)
        opt.step()
        if ((ratio - 1) - (logp - old)).mean().item() > 0.035:
            break


def warmup(net, rng):
    sim = emulator()
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    for it in range(220):
        x = encode(rng.integers(0, 3, 80), random_pose(rng, 80)).repeat_interleave(4, 0)
        with torch.no_grad():
            chosen = act(net, x, 1.0)
            obs = x[torch.arange(len(x)), chosen[0]]
            # The geometric part of training reward is symmetric under a half-turn.
            reward = sim(obs)[:, 0] + 0.85 * obs[:, 15] + 0.32 * obs[:, 17]
        update(net, opt, x, chosen, reward, 4, 1.0, 0.075)
        if it % 50 == 0:
            print(
                "warm", it, float(reward.mean()), float(chosen[-1].mean()), flush=True
            )
    with torch.no_grad():
        net[-1].weight[1:].zero_()
        net[-1].bias[1:].zero_()


def batch(workers, net, rng, n, groups, sigma, test=False):
    seeds = rng.integers(
        20500000 if test else 21000000, 20900000 if test else 22400000, n
    )
    poses = random_pose(rng, n, 0.28 if test else 0.4)
    dr = rng.choice([0.0, 0.0, 0.22, 0.55] if not test else [0.0, 0.0, 0.24], n)
    x = encode(seeds, poses).repeat_interleave(groups, 0)
    with torch.no_grad():
        chosen = act(net, x, sigma, greedy=test)
    actions = np.column_stack((ANGLES[chosen[0].numpy()], chosen[1].tanh().numpy()))
    jobs = [
        (seeds[i // groups], poses[i // groups], a, dr[i // groups])
        for i, a in enumerate(actions)
    ]
    scores = np.array(list(workers.map(run, jobs)))
    return x, chosen, scores, actions, poses, seeds


def train(epochs=65):
    torch.manual_seed(119124)
    torch.set_num_threads(1)
    rng = np.random.default_rng(119124)
    net = model(19, 4)
    warmup(net, rng)
    opt = torch.optim.Adam(net.parameters(), lr=0.00083)
    history = []
    best = -np.inf
    with pool() as workers:
        for it in range(epochs + 1):
            if it % 13 == 0:
                save(net, OUT / f"actor_{it:03d}.npz")
                _, _, s, actions, poses, seeds = batch(
                    workers, net, np.random.default_rng(5009), 240, 1, 0.25, True
                )
                metric = float(
                    s[:, 1].mean()
                    + 0.12 * s[:, 2].mean()
                    - 0.22 * s[:, 3].mean()
                    + 0.04 * s[:, 0].mean()
                )
                history.append(
                    {
                        "step": it,
                        "metric": metric,
                        "success": int(s[:, 1].sum()),
                        "lift": int(s[:, 2].sum()),
                        "fault": int(s[:, 3].sum()),
                    }
                )
                print("dev", history[-1], flush=True)
                np.savez(
                    OUT / f"dev_{it:03d}.npz",
                    scores=s,
                    actions=actions,
                    poses=poses,
                    seeds=seeds,
                )
                if metric > best:
                    save(net, OUT / "selected.npz")
                    best = metric
                (OUT / "history.json").write_text(json.dumps(history, indent=2))
            if it == epochs:
                break
            sigma = 0.29 - 0.14 * it / epochs
            x, chosen, s, _, _, _ = batch(workers, net, rng, 48, 2, sigma)
            reward = torch.tensor(s[:, 0], dtype=torch.float32)
            update(net, opt, x, chosen, reward, 2, sigma, 0.011)
            if it % 3 == 0:
                print(
                    "train",
                    it,
                    s[:, :4].mean(0).round(3),
                    round(float(chosen[-1].mean()), 2),
                    flush=True,
                )


if __name__ == "__main__":
    train()
