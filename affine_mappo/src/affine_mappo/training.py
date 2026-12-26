"""Centralized value fitting and per-leader PPO ratios for shared team rollouts."""
from dataclasses import asdict
from functools import partial
import json
import math
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
import yaml

from .env import make_env
from .networks import (LOG_STD_MAX, LOG_STD_MIN, CentralCritic, InferencePolicy, SharedActor,
                       squashed_entropy, squashed_log_prob, tensor_obs)
from .observations import LEGACY_LOCAL_DIM, LOCAL_DIM


CHECKPOINT_FORMAT = "affine_mappo_v2"
LEGACY_FORMAT = "affine_mappo_v1"
HERMITE_POINTS, HERMITE_WEIGHTS = np.polynomial.hermite.hermgauss(9)
HERMITE_WEIGHTS /= math.sqrt(math.pi)


def device_for(name):
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name)


def read_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format") not in (CHECKPOINT_FORMAT, LEGACY_FORMAT):
        raise ValueError("Expected an affine_mappo checkpoint.")
    return checkpoint


def initialize_actor(actor, checkpoint):
    weights = dict(checkpoint["actor"])
    if checkpoint["format"] == LEGACY_FORMAT:
        previous = weights["local_encoder.0.weight"]
        expanded = previous.new_zeros(actor.local_encoder[0].weight.shape)
        expanded[:, :LEGACY_LOCAL_DIM] = previous[:, :LEGACY_LOCAL_DIM]
        expanded[:, LOCAL_DIM:] = previous[:, LEGACY_LOCAL_DIM:]
        weights["local_encoder.0.weight"] = expanded
        for suffix in ("weight", "bias"):
            for layer in (0, 2):
                weights[f"action_encoder.{layer}.{suffix}"] = weights.pop(f"action_head.{layer}.{suffix}")
            weights[f"mean_head.{suffix}"] = weights.pop(f"action_head.4.{suffix}")
        log_std = weights.pop("log_std")
        weights["log_std_head.weight"] = log_std.new_zeros(actor.log_std_head.weight.shape)
        weights["log_std_head.bias"] = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
    actor.load_state_dict(weights)


def load_policy(path, device):
    checkpoint = read_checkpoint(path)
    if checkpoint["format"] == LEGACY_FORMAT:
        raise ValueError("A v1 policy used dynamic-frame actions. Use train.py --init-from to warm-start v2.")
    actor = SharedActor().to(device)
    initialize_actor(actor, checkpoint)
    return InferencePolicy(actor, device)


def team_gae(rewards, values, next_values, done, gamma, lam=0.95):
    advantages = np.empty_like(values)
    future = np.zeros_like(values[0])
    for t in reversed(range(len(values))):
        delta = rewards[t] + gamma * next_values[t] - values[t]
        future = delta + gamma * lam * (~done[t]) * future
        advantages[t] = future
    return advantages


def clipped_actor_loss(new_log, old_log, team_advantage, clip_range):
    ratio = (new_log - old_log).exp()
    advantage = team_advantage.unsqueeze(-1)
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - clip_range, 1 + clip_range) * advantage).mean()


def stack_obs(rows):
    return {name: np.stack([obs[name] for obs in rows]) for name in rows[0]}


def exploration_metrics(distances, means, deviations):
    # Deterministic quadrature estimates action spread without another draw
    # from the training RNG. Clip only floating-point cancellation in variance.
    actions = np.tanh(means[..., None] + math.sqrt(2) * deviations[..., None] * HERMITE_POINTS)
    variance = (actions**2) @ HERMITE_WEIGHTS - (actions @ HERMITE_WEIGHTS)**2
    action_stds = np.sqrt(variance.clip(min=0))
    result = {}
    edges = (0.0, 2.0, 4.0, 8.0, np.inf)
    labels = ("0_to_2m", "2_to_4m", "4_to_8m", "8m_plus")
    for low, high, label in zip(edges[:-1], edges[1:], labels, strict=True):
        mask = (distances >= low) & (distances < high)
        prefix = f"exploration/{label}"
        result[f"{prefix}/samples"] = int(mask.sum())
        if mask.any():
            std_x, std_y = deviations[mask].mean(axis=(0, 1))
            action_x, action_y = action_stds[mask].mean(axis=(0, 1))
            result.update({f"{prefix}/latent_std_x": float(std_x), f"{prefix}/latent_std_y": float(std_y),
                           f"{prefix}/action_std_x": float(action_x), f"{prefix}/action_std_y": float(action_y)})
    return result


@torch.no_grad()
def collect(env, obs, actor, critic, ticks, device, gamma):
    observations, latents, old_log, rewards, values, ends = [], [], [], [], [], []
    timeout_values = np.full((ticks, env.num_envs), np.nan, dtype=np.float32)
    completed = []
    goal_distances, means, stds = [], [], []
    for t in range(ticks):
        inputs = tensor_obs(obs, device)
        dist = actor(inputs)
        latent = dist.sample()
        goal_distances.append(obs["goal_distance_m"][..., 0])
        means.append(dist.loc.cpu().numpy())
        stds.append(dist.scale.cpu().numpy())
        action = latent.tanh().flatten(-2).cpu().numpy()
        old_log.append(squashed_log_prob(dist, latent).cpu().numpy())
        values.append(critic(inputs).cpu().numpy())
        latents.append(latent.cpu().numpy())
        observations.append(obs)

        obs, reward, done, infos = env.step(action)
        rewards.append(reward)
        ends.append(done)
        timeouts = []
        terminal_obs = []
        for i, info in enumerate(infos):
            if done[i]:
                completed.append(info)
                if info.get("TimeLimit.truncated"):
                    timeouts.append(i)
                    terminal_obs.append(info["terminal_observation"])
        if timeouts:
            timeout_values[t, timeouts] = critic(tensor_obs(stack_obs(terminal_obs), device)).cpu().numpy()

    values = np.stack(values)
    done = np.stack(ends)
    next_values = np.concatenate((values[1:], critic(tensor_obs(obs, device)).cpu().numpy()[None]))
    next_values[done] = np.nan_to_num(timeout_values[done], nan=0.0)
    advantages = team_gae(np.stack(rewards), values, next_values, done, gamma)
    exploration = exploration_metrics(np.stack(goal_distances), np.stack(means), np.stack(stds))
    training_data = stack_obs(observations), np.stack(latents), np.stack(old_log), advantages, advantages + values
    return obs, training_data, completed, exploration


def update(actor, critic, optimizer, data, config, entropy_coef, device):
    observations, latents, old_log, advantage, returns = data
    observations = {name: tensor.flatten(0, 1) for name, tensor in tensor_obs(observations, device).items()}
    latents, old_log, advantage, returns = [torch.as_tensor(x, device=device).flatten(0, 1)
                                            for x in (latents, old_log, advantage, returns)]
    if len(advantage) > 1:
        advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6)
    logs = {}
    for _ in range(config.n_epochs):
        indices = torch.randperm(len(advantage), device=device)
        for batch in indices.split(config.batch_size):
            inputs = {name: tensor[batch] for name, tensor in observations.items()}
            dist = actor(inputs)
            log_prob = squashed_log_prob(dist, latents[batch])
            with torch.no_grad():
                log_ratio = log_prob - old_log[batch]
                kl = (log_ratio.expm1() - log_ratio).mean()
            if logs and kl.item() > 1.5 * config.target_kl:
                return logs
            policy_loss = clipped_actor_loss(log_prob, old_log[batch], advantage[batch], config.clip_range)
            value_loss = F.mse_loss(critic(inputs), returns[batch])
            entropy = squashed_entropy(dist)
            loss = policy_loss + 0.5 * value_loss - entropy_coef * entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite MAPPO objective.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # Inspect representative trainable layers before clipping.
            for name, parameter in (("actor_cnn", actor.lidar.convolutions[0].weight),
                                    ("cross_query", actor.query.weight), ("cross_key", actor.key.weight),
                                    ("cross_value", actor.value.weight),
                                    ("critic_cnn", critic.lidar.convolutions[0].weight),
                                    ("log_std_head", actor.log_std_head.weight)):
                logs[name + "_grad"] = parameter.grad.norm().item() if parameter.grad is not None else 0.0
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5, error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
            logs.update(policy_loss=policy_loss.item(), value_loss=value_loss.item(), approximate_kl=kl.item(),
                        squashed_entropy=entropy.item())
    return logs


def save_model(path, actor, critic, optimizer, env, steps):
    stats = None
    if isinstance(env, VecNormalize):
        rms = env.ret_rms
        stats = [float(rms.mean), float(rms.var), float(rms.count)]
    temporary = path.with_suffix(".tmp")
    torch.save(dict(format=CHECKPOINT_FORMAT, actor=actor.state_dict(), critic=critic.state_dict(),
                    optimizer=optimizer.state_dict(), steps=steps, reward_stats=stats), temporary)
    temporary.replace(path)


def train(experiment, root, *, resume=None, initialize=None, randomize_leaders=False):
    cfg, ppo = experiment.training, experiment.ppo
    environment = experiment.environment
    if environment.followers and environment.follower_control != "distributed":
        raise ValueError("MAPPO with followers requires follower_control: distributed.")
    budget = cfg.timesteps or (cfg.open_timesteps if environment.stage == 1 else cfg.obstacle_timesteps)
    count = cfg.num_envs
    if budget % count or budget < 2:
        raise ValueError("Training steps must be divisible by num_envs and at least 2.")
    ticks_per_rollout = math.ceil(ppo.rollout_steps / count)
    device = device_for(cfg.device)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(cfg.seed)
    actor, critic = SharedActor().to(device), CentralCritic().to(device)
    if cfg.reset_action_std is None and environment.parking and ppo.parking_action_std is not None:
        actor.reset_exploration(ppo.parking_action_std)
    learning_rate = ppo.open_learning_rate if environment.stage == 1 else ppo.learning_rate
    entropy_coef = ppo.open_ent_coef if environment.stage == 1 else ppo.ent_coef
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=learning_rate, eps=1e-5)
    steps, snapshot = 0, None
    if resume or initialize:
        snapshot = read_checkpoint(resume or initialize)
        if resume and snapshot["format"] == LEGACY_FORMAT:
            raise ValueError("Use --init-from for a v1 checkpoint. Its optimizer and action frame differ from v2.")
        initialize_actor(actor, snapshot)
        critic.load_state_dict(snapshot["critic"])
        if resume:
            optimizer.load_state_dict(snapshot["optimizer"])
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            steps = int(snapshot["steps"])
    if cfg.reset_action_std is not None:
        actor.reset_exploration(cfg.reset_action_std)

    parent = root / Path(cfg.output_dir)
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"stage{environment.stage}_", dir=parent))
    checkpoint_dir = out / "checkpoints"
    checkpoint_dir.mkdir()
    (out / "experiment.yaml").write_text(yaml.safe_dump(asdict(experiment), sort_keys=False), encoding="utf-8")
    print(f"run_dir={out}", flush=True)
    factories = [partial(make_env, environment, cfg.parking_practice_probability,
                         randomize_leaders=randomize_leaders)] * count
    env = DummyVecEnv(factories) if count == 1 else SubprocVecEnv(factories, start_method="spawn")
    try:
        if ppo.normalize_reward:
            env = VecNormalize(env, norm_obs=False, gamma=ppo.gamma, clip_reward=float("inf"))
            if resume and snapshot["reward_stats"] is not None:
                env.ret_rms.mean, env.ret_rms.var, env.ret_rms.count = snapshot["reward_stats"]
        env.seed(cfg.seed + steps)
        obs = env.reset()
        routes = [asdict(route) for route in env.get_attr("follower_routes", indices=0)[0]]
        settings = environment.run_settings()
        settings.update(observation_frame="episode_start_to_final_goal",
                        device=str(device), num_envs=count, initial_steps=steps,
                        resume_from=str(resume) if resume else None, init_from=str(initialize) if initialize else None)
        settings["follower_routes"] = routes
        (out / "run_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        stop = steps + budget
        checkpoint_at = (steps // cfg.checkpoint_steps + 1) * cfg.checkpoint_steps
        start = perf_counter()
        with SummaryWriter(str(out / "tensorboard")) as writer:
            while steps < stop:
                ticks = min(ticks_per_rollout, (stop - steps) // count)
                obs, data, completed, exploration = collect(env, obs, actor, critic, ticks, device, ppo.gamma)
                logs = update(actor, critic, optimizer, data, ppo, entropy_coef, device)
                logs.update(exploration)
                steps += ticks * count
                if completed:
                    logs["episode_success_rate"] = float(np.mean([info["is_success"] for info in completed]))
                for name, value in logs.items():
                    writer.add_scalar("train/" + name, value, steps)
                print(json.dumps(dict(steps=steps, fps=round((steps - settings["initial_steps"]) /
                                                            (perf_counter() - start), 1), **logs)), flush=True)
                if steps >= checkpoint_at:
                    save_model(checkpoint_dir / f"mappo_{steps}_steps.pt", actor, critic, optimizer, env, steps)
                    checkpoint_at = (steps // cfg.checkpoint_steps + 1) * cfg.checkpoint_steps
        path = out / "formation_mappo.pt"
        save_model(path, actor, critic, optimizer, env, steps)
        print(f"checkpoint={path}", flush=True)
        return path
    finally:
        env.close()
