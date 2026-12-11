"""Fixed-seed evaluation on the affine_rl physical task."""

from copy import deepcopy
import json

import numpy as np
import torch

from ..tasks.cooperative_navigation.config import EnvironmentConfig
from ..tasks.cooperative_navigation.env import CooperativeNavigationEnv
from .config import override_environment, select_device
from .runner import build_agent


def evaluate(args):
    device = select_device(args.device)
    if torch.device(device).type == "cpu":
        torch.set_num_threads(1)
    snapshot = torch.load(args.checkpoint, map_location=device, weights_only=True)
    config = deepcopy(snapshot["experiment"])
    override_environment(config, args)
    count = config["evaluation"]["episodes"] if args.episodes is None else args.episodes
    first_seed = config["evaluation"]["first_seed"] if args.first_seed is None else args.first_seed
    if count < 1:
        raise ValueError("--episodes must be positive.")

    settings = EnvironmentConfig(**config["environment"])
    config["environment"].setdefault("followers", settings.followers)
    env = CooperativeNavigationEnv(settings, render_mode="human" if args.render else None)
    rows = []
    try:
        agent = build_agent(env, config, device)
        agent.actor.load_state_dict(snapshot["training_state"]["actor"])
        agent.actor.eval()
        for seed in range(first_seed, first_seed + count):
            obs, _ = env.reset(seed=seed)
            failures = interventions = 0
            total_reward = 0.0
            min_separation = float("inf")
            tracking_errors = []
            neighbor_errors = []
            for step in range(1, settings.max_steps + 1):
                obs, reward, terminated, truncated, info = env.step(agent.act(obs, deterministic=True))
                total_reward += reward
                failures += info["mpc_failures"]
                interventions += info["mpc_interventions"]
                min_separation = min(min_separation, info["min_team_distance"])
                tracking_errors.append(info["formation_error"])
                neighbor_errors.append(info["neighbor_distance_error"])
                if terminated or truncated:
                    break
            rows.append({
                "seed": seed, "steps": step, "reward": total_reward,
                "reason": info["reason"], "is_success": info["is_success"],
                "goal_distance": info["goal_distance"], "max_robot_speed": info["max_robot_speed"],
                "formation_error": info["formation_error"], "shape_error": info["shape_error"],
                "mean_formation_error": float(np.mean(tracking_errors)),
                "mean_neighbor_distance_error": float(np.mean(neighbor_errors)),
                "centroid_reached": info["goal_entry_speed"] is not None,
                "min_team_distance": min_separation, "mpc_failures": failures, "mpc_interventions": interventions,
            })
    finally:
        env.close()
    collided = {"Crash_Obstacle", "Crash_Team", "Wall_Out"}
    summary = {
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_step": snapshot["step"],
        "environment": config["environment"], "episodes": rows,
        "success_rate": sum(row["is_success"] for row in rows) / count,
        "collision_free_reach_rate": sum(row["centroid_reached"] and row["reason"] not in collided
                                         for row in rows) / count,
        "collision_rate": sum(row["reason"] in collided for row in rows) / count,
        "timeout_rate": sum(row["reason"] == "Timeout" for row in rows) / count,
    }
    output = args.output or args.checkpoint.parent / "evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}), flush=True)
    print(f"evaluation={output}", flush=True)
    return summary
