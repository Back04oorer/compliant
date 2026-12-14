"""SB3-compatible gSDE actor and critic, with CUDA-native PPO rollouts."""
from io import BytesIO
import json
from zipfile import ZipFile
import numpy as np
import torch
from torch import nn


def mlp():
    return nn.Sequential(nn.Linear(25,64), nn.Tanh(), nn.Linear(64,64), nn.Tanh())


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp_extractor = nn.Module()
        self.mlp_extractor.policy_net = mlp()
        self.mlp_extractor.value_net = mlp()
        self.action_net = nn.Linear(64,5)
        self.value_net = nn.Linear(64,1)
        self.log_std = nn.Parameter(torch.full((64,5),-1.5))

    def value(self, obs):
        return self.value_net(self.mlp_extractor.value_net(obs)).squeeze(-1)

    def distribution(self, obs):
        features = self.mlp_extractor.policy_net(obs)
        variance = features.detach().square() @ (2*self.log_std).exp() + 1e-6
        return self.action_net(features), variance, features.detach()

    @torch.no_grad()
    def predict(self, obs, deterministic=True):
        x = torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=self.action_net.weight.device)
        return self.action_net(self.mlp_extractor.policy_net(x)).clamp(-1, 1).cpu().numpy(), None


def load_actor(path):
    policy = Policy()
    if path.suffix == '.zip':
        with ZipFile(path) as archive:
            policy.load_state_dict(torch.load(BytesIO(archive.read('policy.pth')), map_location='cpu'))
            policy.num_timesteps = json.loads(archive.read('data'))['num_timesteps']
    else:
        ckpt = torch.load(path, map_location='cpu')
        policy.load_state_dict(ckpt['policy'])
        policy.num_timesteps = ckpt['steps']
        policy.lift_goal = ckpt.get('lift_goal')
        policy.simulation_profile = ckpt.get('simulation_profile')
    return policy
