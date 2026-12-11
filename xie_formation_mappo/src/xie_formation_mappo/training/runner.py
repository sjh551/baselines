"""Collect short physical rollouts and train a shared MAPPO policy."""

import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import yaml

from ..tasks.formation_navigation.config import EnvironmentConfig
from ..tasks.formation_navigation.env import FormationNavigationEnv
from ..tasks.formation_navigation.rewards import OBJECTIVES
from .config import device_for
from .mappo import MAPPO, stack_observations, tensor_observation


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _save_checkpoint(path, model, config, steps):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"policy": model.policy.state_dict(), "optimizer": model.optimizer.state_dict(),
                "experiment": config, "step": steps}, temporary)
    temporary.replace(path)


def make_run_directory(root, relative_path, prefix):
    parent = root / Path(relative_path)
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=parent))


def train(config, root, initial_policy=None):
    settings = config["training"]
    algorithm_settings = config["mappo"]
    env_settings = EnvironmentConfig(**config["environment"])
    config["environment"].setdefault("followers", env_settings.followers)
    environments = settings["num_envs"]
    total = settings["timesteps"]
    limit_values = (environments, total, settings["rollout_steps"], settings["checkpoint_steps"],
                    algorithm_settings["epochs"], algorithm_settings["minibatch_steps"])
    if any(type(value) is not int or value < 1 for value in limit_values) or total % environments:
        raise ValueError("Training sizes must be positive integers and timesteps divisible by num_envs.")
    seed = settings["seed"]
    torch.manual_seed(seed)
    device = device_for(settings["device"])
    if torch.device(device).type == "cpu":
        torch.set_num_threads(1)
    out = None
    if settings["output_dir"] is not None:
        out = make_run_directory(root, settings["output_dir"], f"{env_settings.scenario}_mappo_")
        (out / "experiment.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        (out / "run_settings.json").write_text(
            json.dumps({"seed": seed, "device": str(device), "total_timesteps": total,
                        "initial_weights_loaded": initial_policy is not None,
                        "environment": config["environment"]}, indent=2), encoding="utf-8",
        )
        print(f"run_dir={out}", flush=True)
    world_envs = []
    writer = None
    try:
        for _ in range(environments):
            world_envs.append(FormationNavigationEnv(env_settings))
        writer = SummaryWriter(out / "tensorboard") if out else None
        model = MAPPO(algorithm_settings, device)
        if initial_policy is not None:
            model.policy.load_state_dict(initial_policy)
        obs = [env.reset(seed=seed + i)[0] for i, env in enumerate(world_envs)]
        returns = np.zeros(environments)
        episodes = collisions = successes = updates = steps = 0
        interval = settings["checkpoint_steps"]
        checkpoint_at = interval
        while steps < total:
            rollout = []
            ticks = min(settings["rollout_steps"], (total - steps) // environments)
            scores = []
            for _ in range(ticks):
                stacked = stack_observations(obs)
                with torch.no_grad():
                    inputs = tensor_observation(stacked, device)
                    actions, latent, log_probs = model.policy.act(inputs)
                    values = model.policy.value(inputs)
                next_obs, rewards, terminal, ends = [], [], [], []
                for i, (env, action) in enumerate(zip(world_envs, actions.cpu().numpy(), strict=True)):
                    following, reward, terminated, truncated, info = env.step(action)
                    next_obs.append(following)
                    rewards.append(info["agent_rewards"])
                    scores.append(info["objectives"])
                    terminal.append(terminated)
                    ended = terminated or truncated
                    ends.append(ended)
                    returns[i] += reward
                    if ended:
                        episodes += 1
                        successes += int(info["is_success"])
                        collisions += int(terminated and not info["is_success"])
                        if writer:
                            writer.add_scalar("rollout/episode_reward", returns[i], steps + i + 1)
                            writer.add_scalar("rollout/is_success", info["is_success"], steps + i + 1)
                        returns[i] = 0
                        obs[i] = env.reset()[0]
                    else:
                        obs[i] = following
                rollout.append((
                    stacked, latent.cpu().numpy(), log_probs.cpu().numpy(), np.stack(rewards),
                    stack_observations(next_obs), np.asarray(terminal, dtype=bool),
                    np.asarray(ends, dtype=bool), values.cpu().numpy(),
                ))
                steps += environments
            logs = model.update(rollout)
            updates += 1
            if writer:
                for key, value in logs.items():
                    writer.add_scalar(f"train/{key}", value, steps)
                for key, value in zip(OBJECTIVES, np.mean(scores, axis=0), strict=True):
                    writer.add_scalar(f"rollout/{key}", value, steps)
            if out and steps >= checkpoint_at:
                _save_checkpoint(out / "checkpoints" / f"formation_mappo_{steps}_steps.pt", model, config, steps)
                checkpoint_at = (steps // interval + 1) * interval
            if updates == 1 or updates % 10 == 0:
                print(f"steps={steps} updates={updates} episodes={episodes} collisions={collisions}", flush=True)
        summary = {"steps": steps, "updates": updates, "episodes": episodes,
                   "collisions": collisions, "successes": successes, **logs}
        if out:
            _save_checkpoint(out / "formation_mappo.pt", model, config, steps)
            (out / "training_summary.json").write_text(
                json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8",
            )
        print(json.dumps(summary, allow_nan=False), flush=True)
        return model.policy, out, summary
    finally:
        if writer:
            writer.close()
        for env in world_envs:
            env.close()
