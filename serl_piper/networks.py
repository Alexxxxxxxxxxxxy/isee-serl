from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal, TransformedDistribution
from torch.distributions.transforms import TanhTransform


def _to_tensor(data, device: torch.device) -> torch.Tensor:
    if isinstance(data, torch.Tensor):
        return data.to(device)
    return torch.as_tensor(data, device=device)


class PixelEncoder(nn.Module):
    def __init__(self, obs_shape: Tuple[int, ...], feature_dim: int = 256):
        super().__init__()
        channels = obs_shape[0]
        self.conv = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, *obs_shape)
            flattened = int(np.prod(self.conv(dummy).shape[1:]))

        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.Tanh(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs = obs.float()
        if obs.max() > 1.0:
            obs = obs / 255.0
        return self.proj(self.conv(obs))


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SquashedNormal:
    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        self._mean = mean
        self._std = std
        self._base_dist = Normal(mean, std)
        self._dist = TransformedDistribution(self._base_dist, [TanhTransform(cache_size=1)])

    @property
    def mean(self) -> torch.Tensor:
        return torch.tanh(self._mean)

    def rsample(self) -> torch.Tensor:
        return self._dist.rsample()

    def sample(self) -> torch.Tensor:
        return self._dist.sample()

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        return self._dist.log_prob(value).sum(dim=-1, keepdim=True)


class Actor(nn.Module):
    def __init__(self, feature_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.trunk = MLP(feature_dim, hidden_dim, hidden_dim)
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)

    def forward(self, features: torch.Tensor) -> SquashedNormal:
        hidden = self.trunk(features)
        mean = self.mean(hidden)
        log_std = self.log_std(hidden).clamp(-5.0, 2.0)
        std = log_std.exp()
        return SquashedNormal(mean, std)


class Critic(nn.Module):
    def __init__(self, feature_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.q1 = MLP(feature_dim + action_dim, hidden_dim, 1)
        self.q2 = MLP(feature_dim + action_dim, hidden_dim, 1)

    def forward(self, features: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([features, action], dim=-1)
        return self.q1(x), self.q2(x)


@dataclass
class ActorCriticBatch:
    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    discounts: torch.Tensor
    next_observations: torch.Tensor


class PixelSACModel(nn.Module):
    def __init__(self, obs_shape: Tuple[int, ...], action_dim: int, feature_dim: int, hidden_dim: int):
        super().__init__()
        self.encoder = PixelEncoder(obs_shape, feature_dim=feature_dim)
        self.actor = Actor(feature_dim, action_dim, hidden_dim)
        self.critic = Critic(feature_dim, action_dim, hidden_dim)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def policy(self, obs: torch.Tensor) -> SquashedNormal:
        return self.actor(self.encode(obs))

    def q(self, obs: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.critic(self.encode(obs), action)


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: _to_tensor(value, device) for key, value in batch.items()}
