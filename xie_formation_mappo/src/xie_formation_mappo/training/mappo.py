"""On-policy clipped policy optimization over shared per-robot transitions."""

import numpy as np
import torch
from torch.nn import functional as F

from .policy import FormationPolicy


def tensor_observation(obs, device):
    return {key: torch.as_tensor(value, device=device) for key, value in obs.items()}


def stack_observations(rows):
    return {key: np.stack([row[key] for row in rows]) for key in rows[0]}


def generalized_advantage(rewards, values, next_values, terminated, ended, gamma, lam):
    # Time-limit truncation bootstraps the terminal observation without
    # propagating the next, reset episode's advantage into this one.
    delta = rewards + gamma * (~terminated[..., None]) * next_values - values
    advantage = torch.empty_like(delta)
    future = torch.zeros_like(delta[0])
    for step in range(len(delta) - 1, -1, -1):
        future = delta[step] + gamma * lam * (~ended[step, ..., None]) * future
        advantage[step] = future
    return advantage


class MAPPO:
    def __init__(self, config, device):
        self.config = config
        self.device = torch.device(device)
        self.policy = FormationPolicy().to(device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config["learning_rate"])

    def update(self, rollout):
        cfg = self.config
        obs, action, old_log, reward, next_obs, terminated, done, values = zip(*rollout, strict=True)
        states = tensor_observation(stack_observations(obs), self.device)
        future = tensor_observation(stack_observations(next_obs), self.device)
        latent, old_log_prob, rewards, terminal, ends, old_value = (
            torch.as_tensor(np.stack(series), device=self.device)
            for series in (action, old_log, reward, terminated, done, values)
        )
        with torch.no_grad():
            next_flat = {key: value.flatten(0, 1) for key, value in future.items()}
            next_value = torch.cat([
                self.policy.value({key: value[chunk:chunk + 128] for key, value in next_flat.items()})
                for chunk in range(0, len(next_flat["self"]), 128)
            ]).reshape_as(old_value)
            advantage = generalized_advantage(rewards, old_value, next_value, terminal, ends,
                                              cfg["gamma"], cfg["gae_lambda"])
            returns = (advantage + old_value).flatten(0, 1)
            normalized = ((advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6))
        states = {key: value.flatten(0, 1) for key, value in states.items()}
        count = len(states["self"])
        latent, old_log_prob, normalized = (tensor.flatten(0, 1) for tensor in (latent, old_log_prob, normalized))
        logs = []
        for _ in range(cfg["epochs"]):
            indices = torch.randperm(count, device=self.device)
            for batch in indices.split(cfg["minibatch_steps"]):
                local = {key: value[batch] for key, value in states.items()}
                dist = self.policy.distribution(local)
                log_prob = self.policy.log_prob(dist, latent[batch])
                ratio = (log_prob - old_log_prob[batch]).exp()
                unclipped = ratio * normalized[batch]
                clipped = ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * normalized[batch]
                actor_loss = -torch.minimum(unclipped, clipped).mean()
                target = returns[batch]
                value_loss = F.huber_loss(self.policy.value(local), target, delta=10.0)
                entropy = dist.entropy().sum(dim=-1).mean()
                loss = actor_loss + 0.5 * value_loss - cfg["entropy_coef"] * entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite MAPPO objective.")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), cfg["grad_norm"], error_if_nonfinite=True)
                self.optimizer.step()
                logs.append([float(term.detach()) for term in (actor_loss, value_loss, entropy)])
        return dict(zip(("actor_loss", "value_loss", "entropy"), np.mean(logs, axis=0).tolist(), strict=True))
