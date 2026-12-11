"""Collect PyBullet transitions and run attention-SAC training."""

import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import yaml

from ..tasks.cooperative_navigation.config import EnvironmentConfig
from ..tasks.cooperative_navigation.env import CooperativeNavigationEnv
from ..tasks.cooperative_navigation.observations import SCAN_SIZE, STATE_SIZE
from .config import select_device
from .sac import AttentionSAC, ReplayBuffer


def build_agent(env, config, device):
    params = {key: config["sac"][key] for key in ("learning_rate", "gamma", "tau", "reward_scale")}
    return AttentionSAC(env.num_robots, STATE_SIZE, SCAN_SIZE, device, **params)


def save_checkpoint(path, agent, config, step):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"training_state": agent.checkpoint(), "experiment": config, "step": step}, temporary)
    temporary.replace(path)


def train(config, root, init_from=None):
    settings = config["training"]
    params = config["sac"]
    if (settings["timesteps"] < 1 or settings["warmup_steps"] < 0
            or settings["checkpoint_steps"] < 1 or not 1 <= params["batch_size"] <= params["replay_size"]):
        raise ValueError("Invalid training, replay, or checkpoint limits.")
    seed = settings["seed"]
    torch.manual_seed(seed)
    device = select_device(settings["device"])
    if torch.device(device).type == "cpu":
        torch.set_num_threads(1)
    environment = EnvironmentConfig(**config["environment"])
    config["environment"].setdefault("followers", environment.followers)
    initial = torch.load(init_from, map_location="cpu", weights_only=True) if init_from is not None else None
    if initial is not None:
        source = EnvironmentConfig(**initial["experiment"]["environment"])
        for key in ("followers", "mpc", "lidar_range", "max_linear_speed", "max_yaw_rate"):
            if getattr(source, key) != getattr(environment, key):
                raise ValueError(f"Stage transfer requires the same {key} in both experiments.")

    out = None
    if settings["output_dir"] is not None:
        parent = root / Path(settings["output_dir"])
        parent.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix=f"att_mpc_s{config['environment']['stage']}_", dir=parent))
        (out / "experiment.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        (out / "run_settings.json").write_text(
            json.dumps({"seed": seed, "device": str(device), "total_timesteps": settings["timesteps"],
                        "init_from": str(init_from.resolve()) if init_from is not None else None,
                        "environment": config["environment"]}, indent=2), encoding="utf-8",
        )
        print(f"run_dir={out}", flush=True)

    env = CooperativeNavigationEnv(environment)
    writer = None
    try:
        writer = SummaryWriter(out / "tensorboard") if out else None
        agent = build_agent(env, config, device)
        if initial is not None:
            agent.initialize_from(initial["training_state"])
        replay = ReplayBuffer(params["replay_size"], seed)
        obs, _ = env.reset(seed=seed)
        updates = episodes = failed_solves = interventions = 0
        episode_return = 0.0
        loss_log = {}
        for step in range(1, settings["timesteps"] + 1):
            # The authors collect warm-up transitions with the stochastic actor.
            # The warm-up count delays optimization, not the use of the policy.
            action = agent.act(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            # This matches the paper: critics learn the result of proposing a
            # nominal action. Executed commands are encoded in the next observation.
            replay.add(obs, action, info["agent_rewards"], next_obs, terminated)
            failed_solves += info["mpc_failures"]
            interventions += info["mpc_interventions"]
            episode_return += reward
            if step > settings["warmup_steps"] and replay.size >= params["batch_size"]:
                loss_log = agent.update(replay, params["batch_size"])
                if not all(np.isfinite(value) for value in loss_log.values()):
                    raise FloatingPointError(f"Non-finite SAC update at step {step}: {loss_log}")
                updates += 1
                if writer and (updates == 1 or step % 100 == 0):
                    for key, value in loss_log.items():
                        writer.add_scalar(f"train/{key}", value, step)
            obs = next_obs
            if terminated or truncated:
                episodes += 1
                if writer:
                    writer.add_scalar("rollout/episode_return", episode_return, step)
                    writer.add_scalar("rollout/is_success", info["is_success"], step)
                    writer.add_scalar("rollout/formation_error", info["formation_error"], step)
                episode_return = 0.0
                if step != settings["timesteps"]:
                    obs, _ = env.reset()
            if out and step % settings["checkpoint_steps"] == 0:
                save_checkpoint(out / "checkpoints" / f"att_mpc_{step}_steps.pt", agent, config, step)
            if step % 1000 == 0:
                print(f"steps={step} updates={updates} episodes={episodes} mpc_failures={failed_solves}", flush=True)
        summary = {"steps": step, "updates": updates, "episodes": episodes, "mpc_failures": failed_solves,
                   "mpc_interventions": interventions, **loss_log}
        if out:
            save_checkpoint(out / "att_mpc.pt", agent, config, step)
            (out / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary), flush=True)
        return summary
    finally:
        if writer:
            writer.close()
        env.close()
