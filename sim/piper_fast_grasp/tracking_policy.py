"""NERO TCP policy shared by training and frozen-controller inference."""
import torch
from torch import nn
from torch.distributions import Normal

OBS_DIM = 7 * 3 + 3 + 2 + 2 + 4
ARM_STEP = .055


class ReferenceActor(nn.Module):
    def __init__(self, residual):
        super().__init__()
        from .tracking_prior import ForwardPrior
        self.prior = ForwardPrior().requires_grad_(False)
        self.residual = residual

    def forward(self, obs):
        base = self.prior(obs[..., OBS_DIM:OBS_DIM+7], obs[..., -6:]).clamp(-1, 1)
        return base + .025 * self.residual(obs[..., :OBS_DIM]).tanh()


class Policy(nn.Module):
    def __init__(self, reference_features=False):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(OBS_DIM, 128), nn.Tanh(), nn.Linear(128, 128),
                                   nn.Tanh(), nn.Linear(128, 7))
        self.critic = nn.Sequential(nn.Linear(OBS_DIM + 13*reference_features, 128), nn.Tanh(), nn.Linear(128, 128),
                                    nn.Tanh(), nn.Linear(128, 1))
        nn.init.orthogonal_(self.actor[-1].weight, gain=.01)
        nn.init.zeros_(self.actor[-1].bias)
        if reference_features:
            self.actor = ReferenceActor(self.actor)
        self.log_std = nn.Parameter(torch.full((7,), -3.5 if reference_features else -1.7))

    def distribution(self, obs):
        return Normal(self.actor(obs), self.log_std.exp())
