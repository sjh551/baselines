"""Evaluate the shared task criteria and paper-inspired metrics."""

import json

import numpy as np
import torch

from ..tasks.formation_navigation.config import EnvironmentConfig
from ..tasks.formation_navigation.env import COLLISIONS, FormationNavigationEnv
from ..tasks.formation_navigation.rewards import OBJECTIVES
from .mappo import tensor_observation


def evaluate_policy(policy, config, *, first_seed, episodes, render=False):
    if type(episodes) is not int or episodes < 1:
        raise ValueError("Episode count must be positive.")
    settings = EnvironmentConfig(**config["environment"])
    thresholds = config["evaluation"]["satisfaction"]
    threshold_vector = np.array([thresholds[key] for key in OBJECTIVES])
    rows = []
    env = FormationNavigationEnv(settings, "human" if render else None)
    device = next(policy.parameters()).device
    training = policy.training
    policy.eval()
    try:
        with torch.no_grad():
            for seed in range(first_seed, first_seed + episodes):
                obs, _ = env.reset(seed=seed)
                total = 0.0
                min_team_distance = float("inf")
                scores, norms = [], []
                goal_reached = False
                for step in range(1, settings.max_steps + 1):
                    action = policy.act(tensor_observation(obs, device), deterministic=True)[0]
                    obs, reward, terminated, truncated, info = env.step(action.cpu().numpy())
                    total += reward
                    min_team_distance = min(min_team_distance, info["min_team_distance"])
                    scores.append(info["objectives"])
                    norms.append(info["laplacian_error"])
                    goal_reached |= info["reached"]
                    if terminated or truncated:
                        break
                mean_scores = np.mean(scores, axis=0)
                reached_without_collision = goal_reached and info["reason"] not in COLLISIONS
                rows.append({
                    "seed": seed, "steps": step, "reward": total, "reason": info["reason"],
                    "is_success": info["is_success"], "reached_without_collision": bool(reached_without_collision),
                    "goal_distance": info["goal_distance"], "max_robot_speed": info["max_robot_speed"],
                    "formation_error": info["formation_error"], "shape_error": info["shape_error"],
                    "laplacian_error_mean": float(np.mean(norms)), "min_team_distance": min_team_distance,
                    "objectives": dict(zip(OBJECTIVES, mean_scores.tolist(), strict=True)),
                    "satisfying": bool(reached_without_collision and np.all(mean_scores >= threshold_vector)),
                })
    finally:
        env.close()
        policy.train(training)
    reached = [row for row in rows if row["reached_without_collision"]]
    return {
        "environment": {**config["environment"], "followers": settings.followers},
        "episodes": rows, "satisfaction_thresholds": thresholds,
        "success_rate": sum(row["is_success"] for row in rows) / episodes,
        "collision_rate": sum(row["reason"] in COLLISIONS for row in rows) / episodes,
        "timeout_rate": sum(row["reason"] == "Timeout" for row in rows) / episodes,
        "collision_free_reach_rate": len(reached) / episodes,
        "formation_maintenance": float(np.mean([row["laplacian_error_mean"] for row in reached])) if reached else None,
        "satisfaction_rate": sum(row["satisfying"] for row in rows) / episodes,
    }


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
