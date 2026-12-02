"""Frozen DINOv3 patch observations and an asymmetric PPO policy for B."""
import numpy as np
from gymnasium import spaces
import torch
from torch import nn
from torch.nn import functional as F
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import VecEnvWrapper


class FrozenPatches:
    def __init__(self, weights, device):
        from transformers import DINOv3ViTModel
        self.device = torch.device(device)
        self.model, info = DINOv3ViTModel.from_pretrained(
            weights, local_files_only=True, output_loading_info=True,
            dtype=torch.bfloat16 if self.device.type == 'cuda' else torch.float32)
        if any(info[k] for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
            raise ValueError(f'Incomplete DINOv3 checkpoint: {info}')
        self.model = self.model.to(device).requires_grad_(False).eval()
        cfg = self.model.config
        if cfg.patch_size != 16:
            raise ValueError('Expected a 16-pixel patch encoder')
        self.patch_shape = (8 * 10, cfg.hidden_size)
        self.mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, rgb):
        if rgb.shape[1:] != (120, 160, 3):
            raise ValueError('Expected a batch of 120 x 160 RGB images')
        x = torch.as_tensor(rgb, device=self.device).permute(0, 3, 1, 2).float().div_(255.)
        x = F.pad((x - self.mean) / self.std, (0, 0, 4, 4), mode='replicate')
        features = self.model(x).last_hidden_state[:, 1 + self.model.config.num_register_tokens:]
        return features.to(torch.float16).contiguous().cpu().numpy()


class PatchObservations(VecEnvWrapper):
    """Encode once at collection, including terminal observations used by timeout bootstrapping."""
    def __init__(self, env, encoder):
        self.encoder = encoder
        obs = dict(env.observation_space.spaces)
        del obs['rgb']
        obs['patches'] = spaces.Box(-np.inf, np.inf, encoder.patch_shape, np.float16)
        super().__init__(env, observation_space=spaces.Dict(obs))

    def reset(self):
        obs = self.venv.reset()
        obs['patches'] = self.encoder(obs.pop('rgb'))
        return obs

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        terminals = [info['terminal_observation'] for info in infos if 'terminal_observation' in info]
        rgb = obs.pop('rgb')
        if terminals:
            rgb = np.concatenate([rgb, np.stack([t.pop('rgb') for t in terminals])])
        patches = self.encoder(rgb)
        obs['patches'] = patches[:self.num_envs]
        for terminal, emb in zip(terminals, patches[self.num_envs:]):
            terminal['patches'] = emb
        return obs, rewards, dones, infos


class PatchActor(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        count, width = observation_space['patches'].shape
        super().__init__(observation_space, 4 * 64 + observation_space['proprio'].shape[0])
        self.project = nn.Linear(width, 64)
        self.positions = nn.Parameter(torch.randn(1, count, 64) * .02)
        self.queries = nn.Parameter(torch.randn(1, 4, 64) * .02)
        self.pool = nn.MultiheadAttention(64, 4, batch_first=True)

    def forward(self, obs):
        patches = self.project(obs['patches']) + self.positions
        pooled, _ = self.pool(self.queries.expand(patches.shape[0], -1, -1),
                              patches, patches, need_weights=False)
        return torch.cat((pooled.flatten(1), obs['proprio']), dim=1)


class PoseCritic(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim):
        super().__init__(observation_space, features_dim)
        self.state = nn.Linear(observation_space['proprio'].shape[0] + 7, features_dim)

    def forward(self, obs):
        return self.state(torch.cat((obs['proprio'], obs['box_pose']), dim=1))


class DriftPolicy(MultiInputActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, features_extractor_class=PatchActor, share_features_extractor=True, **kwargs)

    def _build_mlp_extractor(self):
        # SB3 has built the actor once. Install the separate critic before optimizer setup.
        self.share_features_extractor = False
        self.vf_features_extractor = PoseCritic(self.observation_space, self.features_dim)
        super()._build_mlp_extractor()


class RGBActor:
    """Actor-only evaluation from camera and robot observations."""
    def __init__(self, policy, encoder):
        self.policy = policy
        self.encoder = encoder

    def predict(self, observation, deterministic=True):
        patches = self.encoder(observation['rgb'][None])[0]
        return self.policy.predict(dict(patches=patches, proprio=observation['proprio']),
                                   deterministic=deterministic)
