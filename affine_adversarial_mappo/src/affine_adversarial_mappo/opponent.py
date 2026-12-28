"""Independent obstacle PPO. Only local encounters contribute gradients."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from affine_mappo.networks import ACTOR_KEYS, squashed_entropy, squashed_log_prob, tensor_obs
from affine_mappo.training import team_gae
from .arena import FEATURES


def mlp(outputs):
    return nn.Sequential(nn.Linear(FEATURES, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(),
                         nn.Linear(32, outputs))


class Opponent(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = mlp(2)
        self.critic = mlp(1)
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self, features):
        mean, log_std = self.actor(features).chunk(2, dim=-1)
        return Normal(mean, (log_std - 0.5).clamp(-3., 0.).exp())

    def value(self, features):
        return self.critic(features).squeeze(-1) * features[..., -1]


class TeamTurns:
    """The original MAPPO collector sees its original 6-D action interface."""
    def __init__(self, env, obs, opponent, device):
        self.env, self.num_envs = env, env.num_envs
        self.features = obs["opponent"]
        self.opponent, self.device = opponent, device
        self.in_range = 0
        self.hits = 0

    @torch.no_grad()
    def step(self, leaders):
        dist = self.opponent(torch.as_tensor(self.features, device=self.device))
        joint = np.concatenate((leaders, dist.sample().tanh().cpu().numpy()), axis=-1)
        obs, reward, done, infos = self.env.step(joint)
        self.features = obs["opponent"]
        self.in_range += sum(i["opponent_active"] for i in infos)
        self.hits += sum(i["obstacle_hit"] for i in infos)
        return obs, reward, done, infos


@torch.no_grad()
def collect_opponent(env, obs, team, opponent, ticks, device, gamma):
    rows, completed = [], []
    for _ in range(ticks):
        x = obs["opponent"]
        dist = opponent(torch.as_tensor(x, device=device))
        z = dist.sample()
        log = squashed_log_prob(dist, z)
        leaders = team(tensor_obs(obs, device, ACTOR_KEYS)).sample().tanh().flatten(-2)
        joint = torch.cat((leaders, z.tanh()), dim=-1)
        obs, _, done, infos = env.step(joint.cpu().numpy())
        nxt = obs["opponent"].copy()
        for i, info in enumerate(infos):
            if done[i]:
                completed.append(info)
                # Bootstrap time-limit truncations from the last observation,
                # never from the next episode supplied by SB3 auto-reset.
                nxt[i] = info["terminal_observation"]["opponent"] if info["TimeLimit.truncated"] else 0.
        rewards = np.array([info["opponent_reward"] for info in infos], dtype=np.float32)
        rows.append((x, z.cpu().numpy(), log.cpu().numpy(), rewards, nxt, done))
    x, z, old, rewards, nxt, done = [np.stack(column) for column in zip(*rows)]
    values = opponent.value(torch.as_tensor(x, device=device)).cpu().numpy()
    bootstrap = opponent.value(torch.as_tensor(nxt, device=device)).cpu().numpy()
    # An encounter ends on losing local contact or exhausting the travel budget.
    advantages = team_gae(rewards, values, bootstrap, done | (nxt[..., -1] == 0), gamma)
    active = x[..., -1] > 0
    batch = tuple(torch.as_tensor(a[active], device=device) for a in (x, z, old, advantages, values + advantages))
    return obs, batch, completed, dict(active_samples=int(active.sum()), reward_sum=float(rewards.sum()))


def update_opponent(model, optimizer, batch, ppo, limits):
    x, z, old, adv, targets = batch
    if not len(x):
        return {"updated": 0}
    if len(adv) > 1:
        adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
    logs = {}
    for _ in range(ppo.n_epochs):
        for idx in torch.randperm(len(x), device=x.device).split(ppo.batch_size):
            dist = model(x[idx])
            delta = squashed_log_prob(dist, z[idx]) - old[idx]
            kl = (delta.detach().expm1() - delta.detach()).mean().item()
            if logs and kl > 1.5 * ppo.target_kl:
                return logs
            ratio = delta.exp()
            clipped = ratio.clamp(1. - ppo.clip_range, 1. + ppo.clip_range)
            policy_loss = -torch.minimum(ratio * adv[idx], clipped * adv[idx]).mean()
            value_loss = F.mse_loss(model.value(x[idx]), targets[idx])
            entropy = squashed_entropy(dist)
            loss = policy_loss + 0.5 * value_loss - limits.entropy_coef * entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite opponent loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            actor_grad = nn.utils.clip_grad_norm_(model.actor.parameters(), 0.5, error_if_nonfinite=True)
            critic_grad = nn.utils.clip_grad_norm_(model.critic.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
            logs.update(updated=1, policy_loss=policy_loss.item(), value_loss=value_loss.item(),
                        actor_grad=actor_grad.item(), critic_grad=critic_grad.item(), approximate_kl=kl)
    return logs
