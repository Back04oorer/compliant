"""Learn a local joint response by optimizing a forward-kinematic motion cost."""
import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn

from .env import FastGraspEnv


class ForwardPrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(),
                                 nn.Linear(128, 42))
        self.register_buffer('center', torch.zeros(7))
        self.register_buffer('scale', torch.ones(7))

    def gain(self, q):
        features = (q - self.center) / self.scale
        return self.net(features).reshape(-1, 7, 6)

    def forward(self, q, twist):
        # Cartesian command is in metres/radians; action is in units of 0.055 rad.
        return (self.gain(q) @ twist.unsqueeze(-1)).squeeze(-1) / .055


def fit(bank_path, output, iterations):
    rng = np.random.default_rng(63901)
    torch.manual_seed(63901)
    with np.load(bank_path) as bank:
        base = bank['q']
    host = FastGraspEnv()
    host.reset(seed=63901)
    q = base[rng.integers(len(base), size=131072)].copy()
    q += rng.normal(size=q.shape)*rng.uniform(.02, .20, size=(len(q), 1))
    q = np.clip(q, *host.limits).astype('f')
    jac = np.zeros((len(q), 6, 7), np.float32)
    dpos, drot = np.zeros((2, 3, host.model.nv))
    for i, angles in enumerate(q):
        host.data.qpos[host.qa] = angles
        mujoco.mj_kinematics(host.model, host.data)
        mujoco.mj_comPos(host.model, host.data)
        mujoco.mj_jacSite(host.model, host.data, dpos, drot, host.tip)
        jac[i, :3], jac[i, 3:] = dpos[:, host.dofs], drot[:, host.dofs]
    host.close()
    q = torch.from_numpy(q).cuda()
    jac = torch.from_numpy(jac).cuda()
    prior = ForwardPrior().cuda()
    prior.center.copy_(q.mean(0))
    prior.scale.copy_(q.std(0).clamp_min(.15))
    optimizer = torch.optim.Adam(prior.parameters(), lr=.002, fused=True)
    identity = torch.eye(6, device='cuda')
    # Sum the predicted forward motion costs for six independent commands.
    # No inverse solve, controller actions, or demonstration targets enter training.
    for i in range(iterations):
        ix = torch.randint(len(q), (1024,), device='cuda')
        gain = prior.gain(q[ix])
        loss = (jac[ix] @ gain - identity).square().sum((1, 2)).mean()
        loss += .001 * gain.square().sum((1, 2)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if i in (iterations*3//4, iterations*9//10):
            for group in optimizer.param_groups:
                group['lr'] *= .35
    tmp = output.with_suffix('.tmp')
    torch.save(prior.cpu().state_dict(), tmp)
    tmp.replace(output)
    print('Forward motion cost', loss.item(), 'poses', len(q), 'iterations', iterations)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bank', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--iterations', type=int, default=12000)
    a = p.parse_args()
    fit(a.bank, a.output, a.iterations)
