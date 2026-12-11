"""SAC updates on joint transitions collected with the MPC in the loop."""

from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from .policy import AttentionCritic, LocalActor


class ReplayBuffer:
    """Lazily allocate chunks so a new run does not reserve the full replay size."""

    def __init__(self, capacity, seed):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.position = self.size = 0
        self.chunk_size = 2048
        self.chunks = {}

    def add(self, obs, action, reward, next_obs, terminated):
        transition = (obs["state"], obs["lidar"], action, reward,
                      next_obs["state"], next_obs["lidar"], np.float32(terminated))
        chunk, row = divmod(self.position, self.chunk_size)
        if chunk not in self.chunks:
            count = min(self.chunk_size, self.capacity - chunk * self.chunk_size)
            self.chunks[chunk] = [np.empty((count, *item.shape), dtype=np.float32) for item in transition]
        for array, item in zip(self.chunks[chunk], transition, strict=True):
            array[row] = item
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch, device):
        rows = []
        for index in self.rng.integers(self.size, size=batch):
            chunk, row = divmod(int(index), self.chunk_size)
            rows.append([column[row] for column in self.chunks[chunk]])
        return tuple(torch.as_tensor(np.stack(column), device=device) for column in zip(*rows, strict=True))


class AttentionSAC:
    def __init__(self, agents, state_size, scan_size, device, *, learning_rate, gamma, tau, reward_scale):
        self.device = torch.device(device)
        self.actor = LocalActor(state_size, scan_size).to(self.device)
        self.critic = AttentionCritic(state_size, scan_size, agents).to(self.device)
        self.target = deepcopy(self.critic).requires_grad_(False).eval()
        self.log_alpha = torch.tensor(np.log(0.1), dtype=torch.float32, device=self.device, requires_grad=True)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=learning_rate)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=learning_rate)
        self.gamma, self.tau, self.reward_scale = gamma, tau, reward_scale

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        state = torch.as_tensor(obs["state"], device=self.device)
        scan = torch.as_tensor(obs["lidar"], device=self.device)
        actions, _ = self.actor(state, scan, deterministic)
        return actions.cpu().numpy()

    def update(self, replay, batch_size):
        state, scan, nominal, reward, next_state, next_scan, terminated = replay.sample(batch_size, self.device)
        alpha = self.log_alpha.detach().exp()
        with torch.no_grad():
            next_actions, next_log_probs = self.actor(next_state, next_scan)
            t1, t2 = self.target(next_state, next_scan, next_actions)
            target = self.reward_scale * reward + self.gamma * (1 - terminated[:, None]) * (
                torch.minimum(t1, t2) - alpha * next_log_probs
            )
        q1, q2 = self.critic(state, scan, nominal)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()

        self.critic.requires_grad_(False).eval()
        actions, log_probs = self.actor(state, scan)
        q1, q2 = self.critic(state, scan, actions)
        actor_loss = (alpha * log_probs - torch.minimum(q1, q2)).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.2)
        self.actor_optimizer.step()
        self.critic.requires_grad_(True).train()

        alpha_loss = -(self.log_alpha.exp() * (log_probs.detach() - 2)).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()

        with torch.no_grad():
            for target_p, online_p in zip(self.target.parameters(), self.critic.parameters(), strict=True):
                target_p.lerp_(online_p, self.tau)
            for target_b, online_b in zip(self.target.buffers(), self.critic.buffers(), strict=True):
                target_b.copy_(online_b)
        return {
            "actor_loss": float(actor_loss.detach()),
            "critic_loss": float(critic_loss.detach()),
            "alpha": float(self.log_alpha.detach().exp()),
        }

    def checkpoint(self):
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target": self.target.state_dict(),
            "log_alpha": self.log_alpha.detach(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
        }

    def initialize_from(self, saved):
        """Transfer the actor, critic and their optimizers across scenarios."""
        self.actor.load_state_dict(saved["actor"])
        self.critic.load_state_dict(saved["critic"])
        self.target.load_state_dict(self.critic.state_dict())
        self.actor_optimizer.load_state_dict(saved["actor_optimizer"])
        self.critic_optimizer.load_state_dict(saved["critic_optimizer"])
