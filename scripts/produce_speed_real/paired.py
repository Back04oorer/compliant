"""Clipped PPO update for mirrored samples of a time-correlated action head."""

import numpy as np


def update(theta, opt, noise, sigma, rewards, clip, *, floor=1.0, pooled=False):
    import torch

    diff = np.clip(rewards[..., 0] - rewards[..., 1], -clip, clip)
    scale = np.maximum(floor, diff.std(axis=None if pooled else 0))
    advantage = torch.tensor(np.stack([diff, -diff]) / scale)
    samples = torch.tensor(np.stack([noise, -noise]))
    ref = theta.detach().clone()
    for _ in range(4):
        shift = theta - ref
        ratio = torch.exp(((samples - 0.5 * shift) * shift).sum((-1, -2)) / sigma**2)
        loss = -torch.minimum(
            ratio * advantage, ratio.clamp(0.8, 1.2) * advantage
        ).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
