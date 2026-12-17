"""Causal continuous wrist response for the J Student. Shared by PPO and replay."""
from pathlib import Path

import torch

from .legion_observer import features, model

ROOT = Path('outputs/pose_student')
STUDENT = ROOT/'timing_10/curve5/ppo_000.pt'
ENCODER = ROOT/'legion_observer_08/aug05c3/observer.pt'
VERSION = 'nero-continuous-j-1'
INPUTS = 16
OUTPUTS = 4


def encoder():
    ck = torch.load(ENCODER, map_location='cpu', weights_only=True)
    if ck['history'] != 5 or not ck['reference']:
        raise ValueError('Expected five samples with a free-motion reference')
    net = model(5)
    net.load_state_dict(ck['model'])
    return net.requires_grad_(False).eval()


def encode(net, rows):
    """Use the neural output directly, with no threshold, voting or time veto."""
    # Two leading samples supply the first differences of the last five rows.
    z = net(features(rows)[:, -5:].flatten(1))
    return z[:, :3]*10., z[:, 3:4].sigmoid()


class Continuous:
    """History of expected loads. Zero initialization represents empty history."""
    def __init__(self, like):
        self.history = like.new_zeros((len(like), 12, 3))

    def push(self, force, probability):
        self.history = torch.cat((self.history[:, 1:], (force*probability)[:, None]), 1)

    def inputs(self, x, prior):
        recent = self.history[:, -3:].mean(1)
        past = self.history[:, :-3].mean(1)
        load = torch.cat((recent, past), 1).div(6.).tanh()
        mag = torch.stack((recent.norm(dim=1), past.norm(dim=1)), 1).div(6.).tanh()
        task = torch.cat((prior[:, :3]*100., prior[:, 4:5], x[:, [2, 7]], x[:, :2]), 1).tanh()
        return torch.cat((load, mag, task*mag.mean(1, keepdim=True)), 1)

    def action(self, weights, x, prior):
        """All four response channels are learned. No state machine or trajectory target."""
        obs = self.inputs(x, prior)
        y = (weights @ obs.unsqueeze(-1)).squeeze(-1).tanh()
        out = prior.clone()
        out[:, :3] += .012*y[:, :3]
        out[:, 4] = (prior[:, 4]+.45*y[:, 3]).clamp(-1., 1.)
        return out
