"""Shared local actor and centralized twin attention critic."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def scan_encoder(scan_size):
    return nn.Sequential(
        nn.Conv1d(1, 32, 5), nn.ReLU(), nn.Conv1d(32, 32, 3), nn.ReLU(),
        nn.Flatten(), nn.Linear(32 * (scan_size - 6), 256), nn.ReLU(), nn.Linear(256, 10),
    )


def mlp(input_size, output_size, activation=nn.ReLU):
    return nn.Sequential(nn.Linear(input_size, 256), activation(),
                         nn.Linear(256, 256), activation(), nn.Linear(256, output_size))


class LocalActor(nn.Module):
    def __init__(self, state_size, scan_size):
        super().__init__()
        self.lidar = scan_encoder(scan_size)
        self.mean = mlp(state_size + 10, 2, nn.GELU)
        self.log_std = mlp(state_size + 10, 2, nn.GELU)
        nn.init.constant_(self.log_std[-1].bias, -0.5)

    def forward(self, state, scan, deterministic=False):
        lidar = self.lidar(scan.reshape(-1, 1, scan.shape[-1])).reshape(*state.shape[:-1], 10)
        local = torch.cat((state, lidar), dim=-1)
        mean = self.mean(local)
        std = self.log_std(local).clamp(-5.0, 1.0).exp()
        normal = torch.distributions.Normal(mean, std)
        raw = mean if deterministic else normal.rsample()
        forward = raw[..., 0].sigmoid()
        turn = raw[..., 1].tanh()
        action = torch.stack((forward, turn), dim=-1)
        # Match the upstream SAC_ATT bounded squashing correction (ACTION_MAX = 0.75)
        # so cruising (v -> 1) and braking (v -> 0) do not produce unbounded log-probs.
        log_jacobian = torch.log(1.0 - (0.75 * action).pow(2) + 1e-6)
        return action, (normal.log_prob(raw) - log_jacobian).sum(dim=-1)


class AttentionCritic(nn.Module):
    def __init__(self, state_size, scan_size, agents):
        super().__init__()
        self.agents = agents
        self.heads = 4
        self.head_size = 32
        width = self.heads * self.head_size
        self.lidar = scan_encoder(scan_size)
        self.encoder = nn.Sequential(nn.LayerNorm(state_size + 12, elementwise_affine=False),
                                     nn.Linear(state_size + 12, width), nn.LeakyReLU())
        self.keys = nn.Linear(width, width, bias=False)
        self.values = nn.Sequential(nn.Linear(width, width), nn.LeakyReLU())
        self.queries = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in range(agents))
        self.q1 = mlp(2 * width, 1)
        self.q2 = mlp(2 * width, 1)
        self.register_buffer("self_mask", torch.eye(agents, dtype=torch.bool))

    def forward(self, state, scan, actions):
        batch, agents, _ = state.shape
        lidar = self.lidar(scan.reshape(batch * agents, 1, -1)).reshape(batch, agents, 10)
        flat = torch.cat((state, actions, lidar), dim=-1).flatten(0, 1)
        encoded = self.encoder(flat).reshape(batch, agents, -1)
        query = torch.stack([layer(encoded[:, i]) for i, layer in enumerate(self.queries)], dim=1)
        query = query.reshape(batch, agents, self.heads, self.head_size).transpose(1, 2)
        keys = self.keys(encoded).reshape(batch, agents, self.heads, self.head_size).transpose(1, 2)
        values = self.values(encoded).reshape(batch, agents, self.heads, self.head_size).transpose(1, 2)
        logits = (query @ keys.transpose(-1, -2)) / math.sqrt(self.head_size)
        weights = logits.masked_fill(self.self_mask, -torch.inf).softmax(dim=-1)
        context = (weights @ values).transpose(1, 2).reshape(batch, agents, -1)
        features = torch.cat((encoded, context), dim=-1)
        return self.q1(features).squeeze(-1), self.q2(features).squeeze(-1)
