"""Decentralized shared actor and a separate centralized value network."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal

from .observations import FOLLOWER_DIM, LOCAL_DIM, ROBOT_DIM, TEAM_DIM


WIDTH = 64
SCAN_FEATURES = 32
ACTION_DIM = 2  # Per-leader task-frame velocity proposal.
LOG_STD_MIN = math.log(0.03)
LOG_STD_MAX = math.log(1.0)
ACTOR_KEYS = ("local", "lidar", "peers", "followers", "follower_lidar", "follower_mask")


class CircularLiDAR(nn.Module):
    def __init__(self):
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv1d(1, 16, 7, stride=3, padding=3, padding_mode="circular"), nn.SiLU(),
            nn.Conv1d(16, 16, 5, stride=2, padding=2, padding_mode="circular"), nn.SiLU(),
            nn.AdaptiveAvgPool1d(12), nn.Flatten(), nn.Linear(16 * 12, SCAN_FEATURES), nn.SiLU(),
        )

    def forward(self, scans):
        return self.convolutions(scans.reshape(-1, 1, scans.shape[-1])).reshape(
            *scans.shape[:-1], SCAN_FEATURES)


class SharedActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.lidar = CircularLiDAR()
        self.local_encoder = nn.Sequential(nn.Linear(LOCAL_DIM + SCAN_FEATURES, WIDTH), nn.Tanh())
        self.query = nn.Linear(WIDTH, WIDTH)
        follower_input = FOLLOWER_DIM + SCAN_FEATURES
        self.key = nn.Linear(follower_input, WIDTH)
        self.value = nn.Linear(follower_input, WIDTH)
        # Leader-only rollouts never train this branch. Start with a neutral
        # contribution on first contact with real follower packets.
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)
        self.peer = nn.Sequential(nn.Linear(4, WIDTH), nn.Tanh())
        self.action_encoder = nn.Sequential(
            nn.Linear(3 * WIDTH, WIDTH), nn.Tanh(),
            nn.Linear(WIDTH, WIDTH), nn.Tanh(),
        )
        self.mean_head = nn.Linear(WIDTH, ACTION_DIM)
        self.log_std_head = nn.Linear(WIDTH, ACTION_DIM)
        nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
        nn.init.constant_(self.log_std_head.bias, math.log(0.4))

    @torch.no_grad()
    def reset_exploration(self, std):
        self.log_std_head.weight.zero_()
        self.log_std_head.bias.fill_(min(LOG_STD_MAX, max(LOG_STD_MIN, math.log(std))))

    def encode_local(self, state, lidar):
        return self.local_encoder(torch.cat((state, self.lidar(lidar)), dim=-1))

    def message(self, own, followers, scans, mask):
        if followers.shape[-2] == 0:
            return torch.zeros_like(own)
        follower_scan = self.lidar(torch.where(mask[..., None], scans, 0))
        packet = torch.cat((torch.where(mask[..., None], followers, 0), follower_scan), dim=-1)
        scores = (self.key(packet) * self.query(own).unsqueeze(-2)).sum(-1) / math.sqrt(WIDTH)
        weights = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(dim=-1) * mask
        return (self.value(packet) * weights[..., None]).sum(dim=-2)

    def local_distribution(self, own, peers, messages):
        features = torch.cat((own, self.peer(peers).mean(-2), messages), dim=-1)
        hidden = self.action_encoder(features)
        log_std = self.log_std_head(hidden).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return Normal(self.mean_head(hidden), log_std.exp())

    def forward(self, obs):
        # Vectorized execution of two distributed passes. A leader produces
        # its own message, then receives the pooled follower summaries.
        own = self.encode_local(obs["local"], obs["lidar"])
        messages = self.message(own, obs["followers"], obs["follower_lidar"], obs["follower_mask"])
        received = messages.mean(-2, keepdim=True).expand_as(own)
        return self.local_distribution(own, obs["peers"], received)


def squashed_log_prob(distribution, latent):
    correction = 2 * (math.log(2) - latent - F.softplus(-2 * latent))
    return (distribution.log_prob(latent) - correction).sum(-1)


def squashed_entropy(distribution):
    return -squashed_log_prob(distribution, distribution.rsample()).mean()


class CentralCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.lidar = CircularLiDAR()
        self.token = nn.Sequential(nn.Linear(ROBOT_DIM + SCAN_FEATURES, WIDTH), nn.Tanh())
        self.query = nn.Linear(TEAM_DIM, WIDTH)
        self.value = nn.Sequential(nn.Linear(WIDTH + TEAM_DIM, WIDTH), nn.Tanh(), nn.Linear(WIDTH, 1))

    def forward(self, obs):
        tokens = self.token(torch.cat((obs["robots"], self.lidar(obs["robot_lidar"])), dim=-1))
        team = obs["team"]
        scores = (tokens * self.query(team).unsqueeze(-2)).sum(-1) / math.sqrt(WIDTH)
        pooled = (tokens * scores.softmax(dim=-1).unsqueeze(-1)).sum(dim=-2)
        return self.value(torch.cat((pooled, team), dim=-1)).squeeze(-1)


def tensor_obs(obs, device, keys=None):
    return {name: torch.as_tensor(obs[name], device=device) for name in (keys or obs)}


class InferencePolicy:
    def __init__(self, actor, device):
        self.actor = actor.eval()
        self.device = device

    @torch.no_grad()
    def predict(self, observation, deterministic=True):
        dist = self.actor(tensor_obs(observation, self.device, ACTOR_KEYS))
        latent = dist.mean if deterministic else dist.sample()
        return latent.tanh().flatten(-2).cpu().numpy(), None
