"""Shared actor and per-agent value head with separate partial-attention encoders."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..tasks.formation_navigation.observations import FEATURES


def _feedforward(width):
    return nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))


class PartialAttentionEncoder(nn.Module):
    def __init__(self, width=32, heads=4):
        super().__init__()
        self.embeddings = nn.ModuleDict({
            key: nn.Sequential(nn.Linear(dims, width), nn.GELU(), nn.Linear(width, width))
            for key, dims in FEATURES.items()
        })
        self.self_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.self_pre_norm = nn.LayerNorm(width)
        self.self_ff_norm = nn.LayerNorm(width)
        self.cross_pre_norm = nn.LayerNorm(width)
        self.cross_ff_norm = nn.LayerNorm(width)
        self.self_ff = _feedforward(width)
        self.cross_ff = _feedforward(width)

    def forward(self, observations):
        shape = observations["self"].shape[:-1]
        tokens = []
        for key, embed in self.embeddings.items():
            entity = observations[key]
            if key in ("self", "static"):
                entity = entity.unsqueeze(-2)
            entity = entity.reshape(-1, entity.shape[-2], entity.shape[-1])
            tokens.append(embed(entity))
        x = torch.cat(tokens, dim=1)
        dynamic = observations["dynamic_mask"]
        dynamic = dynamic.reshape(-1, dynamic.shape[-1])
        mask = F.pad(dynamic, (x.shape[1] - dynamic.shape[1], 0), value=False)
        x = x.masked_fill(mask[..., None], 0)
        normalized = self.self_pre_norm(x)
        x = x + self.self_attention(normalized, normalized, normalized,
                                    key_padding_mask=mask, need_weights=False)[0]
        x = x + self.self_ff(self.self_ff_norm(x))
        normalized = self.cross_pre_norm(x)
        query = normalized[:, :1]
        context = x[:, :1] + self.cross_attention(query, normalized[:, 1:], normalized[:, 1:],
                                                   key_padding_mask=mask[:, 1:], need_weights=False)[0]
        output = torch.cat((x[:, :1], context), dim=1)
        output = output + self.cross_ff(self.cross_ff_norm(output))
        return output.reshape(*shape, -1)


def _head(output_size, gain):
    layers = []
    size = 64
    for _ in range(3):
        linear = nn.Linear(size, 256)
        nn.init.orthogonal_(linear.weight, math.sqrt(2))
        nn.init.zeros_(linear.bias)
        layers.extend((linear, nn.ELU(), nn.LayerNorm(256)))
        size = 256
    linear = nn.Linear(size, output_size)
    nn.init.orthogonal_(linear.weight, gain)
    nn.init.zeros_(linear.bias)
    return nn.Sequential(*layers, linear)


class FormationPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor_encoder = PartialAttentionEncoder()
        self.critic_encoder = PartialAttentionEncoder()
        self.actor = _head(2, 0.01)
        self.critic = _head(1, 1.0)
        self.log_std = nn.Parameter(torch.full((2,), -0.5))

    def distribution(self, obs):
        mean = self.actor(self.actor_encoder(obs))
        return torch.distributions.Normal(mean, self.log_std.clamp(-5, 1).exp().expand_as(mean))

    @staticmethod
    def log_prob(distribution, latent):
        # Stable Jacobian of tanh, evaluated at the saved pre-squash sample.
        jacobian = 2 * (math.log(2) - latent - F.softplus(-2 * latent))
        return (distribution.log_prob(latent) - jacobian).sum(dim=-1)

    def value(self, obs):
        return self.critic(self.critic_encoder(obs)).squeeze(-1)

    def act(self, obs, deterministic=False):
        distribution = self.distribution(obs)
        latent = distribution.mean if deterministic else distribution.sample()
        return latent.tanh(), latent, self.log_prob(distribution, latent)
