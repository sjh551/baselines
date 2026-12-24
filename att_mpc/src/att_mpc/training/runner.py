"""Collect PyBullet transitions and run attention-SAC training."""

from functools import partial
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time

import numpy as np
from stable_baselines3.common.vec_env import SubprocVecEnv
import torch
from torch.utils.tensorboard import SummaryWriter
import yaml

from ..tasks.cooperative_navigation.config import EnvironmentConfig
from ..tasks.cooperative_navigation.env import CooperativeNavigationEnv
from ..tasks.cooperative_navigation.observations import SCAN_SIZE, STATE_SIZE
from .config import select_device
from .sac import AttentionSAC, ReplayBuffer


def _make_worker_env(environment):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    return CooperativeNavigationEnv(environment)


def _configure_worker_pythonpath(root):
    entries = [str(root / "src"), str(root.parents[1] / "affine_rl" / "src")]
    existing = os.environ.get("PYTHONPATH")
    if existing:
        entries.append(existing)
    os.environ["PYTHONPATH"] = os.pathsep.join(entries)


def build_agent(env, config, device):
    params = {key: config["sac"][key] for key in ("learning_rate", "gamma", "tau", "reward_scale")}
    num_robots = env.num_robots if hasattr(env, "num_robots") else env
    return AttentionSAC(num_robots, STATE_SIZE, SCAN_SIZE, device, **params)


def save_checkpoint(path, agent, config, step):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"training_state": agent.checkpoint(), "experiment": config, "step": step}, temporary)
    temporary.replace(path)


def _run_updates(agent, replay, batch_size, count, step, prev_updates, writer):
    if count < 1:
        return {}, prev_updates
    loss_log = agent.update_many(replay, batch_size, steps=count)
    if not all(np.isfinite(value) for value in loss_log.values()):
        raise FloatingPointError(f"Non-finite SAC update at step {step}: {loss_log}")
    updates = prev_updates + count
    if writer and (prev_updates == 0 or updates // 100 > prev_updates // 100):
        for key, value in loss_log.items():
            writer.add_scalar(f"train/{key}", value, step)
    return loss_log, updates


def train(config, root, init_from=None):
    settings = config["training"]
    params = config["sac"]
    num_envs = settings.setdefault("num_envs", 1)
    update_every = settings.setdefault("update_every", 1)
    if (settings["timesteps"] < 1 or settings["warmup_steps"] < 0
            or settings["checkpoint_steps"] < 1 or num_envs < 1 or update_every < 1
            or not 1 <= params["batch_size"] <= params["replay_size"]):
        raise ValueError("Invalid training, replay, parallel env, or checkpoint limits.")
    num_envs = min(num_envs, settings["timesteps"])
    seed = settings["seed"]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    torch.manual_seed(seed)
    device = select_device(settings["device"])
    torch.set_num_threads(1)
    if torch.device(device).type == "cuda":
        torch.backends.cudnn.benchmark = True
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
                        "num_envs": num_envs, "update_every": update_every,
                        "init_from": str(init_from.resolve()) if init_from is not None else None,
                        "environment": config["environment"]}, indent=2), encoding="utf-8",
        )
        print(f"run_dir={out}", flush=True)

    env = None
    vec_env = None
    writer = None
    start_time = time.perf_counter()
    try:
        writer = SummaryWriter(out / "tensorboard") if out else None
        replay = ReplayBuffer(params["replay_size"], seed)
        updates = episodes = failed_solves = interventions = 0
        loss_log = {}

        if num_envs == 1:
            env = CooperativeNavigationEnv(environment)
            agent = build_agent(env, config, device)
            if initial is not None:
                agent.initialize_from(initial["training_state"])
            obs, _ = env.reset(seed=seed)
            episode_return = 0.0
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
                if step > settings["warmup_steps"] and replay.size >= params["batch_size"] and (
                    (step - settings["warmup_steps"]) % update_every == 0
                ):
                    loss_log, updates = _run_updates(agent, replay, params["batch_size"], 1, step, updates, writer)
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
                    fps = step / max(time.perf_counter() - start_time, 1e-6)
                    print(f"steps={step} updates={updates} episodes={episodes} mpc_failures={failed_solves} fps={fps:.1f}",
                          flush=True)
        else:
            _configure_worker_pythonpath(root)
            num_robots = 7 if environment.followers else 3
            methods = mp.get_all_start_methods()
            start_method = "forkserver" if "forkserver" in methods else "spawn"
            factories = [partial(_make_worker_env, environment) for _ in range(num_envs)]
            vec_env = SubprocVecEnv(factories, start_method=start_method)
            vec_env.seed(seed)
            obs = vec_env.reset()
            agent = build_agent(num_robots, config, device)
            if initial is not None:
                agent.initialize_from(initial["training_state"])

            episode_returns = np.zeros(num_envs, dtype=np.float64)
            rewards_buf = np.empty((num_envs, num_robots), dtype=np.float32)
            terminated_buf = np.zeros(num_envs, dtype=np.float32)
            step = 0
            next_checkpoint = settings["checkpoint_steps"]
            while step < settings["timesteps"]:
                count = min(num_envs, settings["timesteps"] - step)
                next_step = step + count
                actions = agent.act(obs)
                vec_env.step_async(actions)

                # Overlap GPU SAC updates with parallel CPU PyBullet + MPC workers.
                if next_step > settings["warmup_steps"] and replay.size >= params["batch_size"]:
                    due = (next_step - settings["warmup_steps"]) // update_every - updates
                    if due > 0:
                        log, updates = _run_updates(agent, replay, params["batch_size"], due, next_step, updates, writer)
                        loss_log = log

                next_obs, rewards_mean, dones, infos = vec_env.step_wait()
                next_state = next_obs["state"][:count].copy()
                next_lidar = next_obs["lidar"][:count].copy()
                terminated_buf[:count] = 0.0
                for i in range(count):
                    info = infos[i]
                    rewards_buf[i] = info["agent_rewards"]
                    failed_solves += info["mpc_failures"]
                    interventions += info["mpc_interventions"]
                    episode_returns[i] += float(rewards_mean[i])
                    if dones[i]:
                        truncated = bool(info.get("TimeLimit.truncated", False) or info["reason"] == "Timeout")
                        terminated_buf[i] = float(not truncated)
                        terminal_obs = info["terminal_observation"]
                        next_state[i] = terminal_obs["state"]
                        next_lidar[i] = terminal_obs["lidar"]
                        episodes += 1
                        if writer:
                            ep_step = step + i + 1
                            writer.add_scalar("rollout/episode_return", episode_returns[i], ep_step)
                            writer.add_scalar("rollout/is_success", info["is_success"], ep_step)
                            writer.add_scalar("rollout/formation_error", info["formation_error"], ep_step)
                        episode_returns[i] = 0.0

                replay.add_batch(
                    obs["state"][:count], obs["lidar"][:count], actions[:count],
                    rewards_buf[:count], next_state, next_lidar, terminated_buf[:count],
                )
                if next_step > settings["warmup_steps"] and replay.size >= params["batch_size"]:
                    due = (next_step - settings["warmup_steps"]) // update_every - updates
                    if due > 0:
                        log, updates = _run_updates(agent, replay, params["batch_size"], due, next_step, updates, writer)
                        loss_log = log

                obs = next_obs
                prev_step, step = step, next_step
                while out and step >= next_checkpoint:
                    save_checkpoint(out / "checkpoints" / f"att_mpc_{next_checkpoint}_steps.pt",
                                    agent, config, next_checkpoint)
                    next_checkpoint += settings["checkpoint_steps"]
                if step // 1000 > prev_step // 1000:
                    fps = step / max(time.perf_counter() - start_time, 1e-6)
                    print(f"steps={step} updates={updates} episodes={episodes} mpc_failures={failed_solves} fps={fps:.1f}",
                          flush=True)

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
        if vec_env is not None:
            vec_env.close()
        if env is not None:
            env.close()
