"""Evaluate four scenarios paired on the same map, start and destination."""
from collections import Counter
from statistics import fmean
import time

import numpy as np
import torch

from affine_mappo.evaluation import COLLISIONS, evaluate_episode, summarize_parking
from affine_mappo.training import load_policy, read_checkpoint
from .arena import Match
from .limits import Limits
from .opponent import Opponent
from .training import opponent_state


class JointPolicy:
    def __init__(self, team, opponent, render):
        self.team, self.opponent, self.render = team, opponent, render

    @torch.no_grad()
    def predict(self, obs, deterministic=True):
        action, _ = self.team.predict(obs, deterministic=deterministic)
        command = 0.
        if self.opponent is not None and obs["opponent"][-1]:
            x = torch.as_tensor(obs["opponent"], device=self.team.device)
            command = self.opponent(x).mean.tanh().item()
        if self.render:
            time.sleep(0.1)
        return np.append(action, np.float32(command)), None


def evaluate(checkpoint, task, seeds, modes, device, opponent_from=None, parking=False, render=False):
    team = load_policy(checkpoint, device)
    snapshot = read_checkpoint(opponent_from or checkpoint)
    limits = Limits()
    opponent = None
    if "learned" in modes or opponent_from or "adversarial" in snapshot:
        extra = opponent_state(snapshot)
        limits = Limits(**extra["limits"])
        opponent = Opponent().to(device).eval()
        opponent.load_state_dict(extra["model"])
    results = {}
    for mode in modes:
        policy = JointPolicy(team, opponent if mode == "learned" else None, render)
        env = Match(task, limits, mode, render_mode="human" if render else None)
        episodes = []
        try:
            for seed in seeds:
                row = evaluate_episode(env, policy, seed, sustained_parking=parking)
                w = env.world
                row.update(obstacle_hit=env.hit, active_steps=env.active_steps,
                           min_center_distance_m=env.min_distance if w.body is not None else None,
                           anchor_xy=w.anchor.tolist() if w.body is not None else None,
                           travel_m=w.motion.travel, peak_speed_mps=w.motion.peak_speed)
                episodes.append(row)
        finally:
            env.close()
        summary = dict(success_rate=fmean(r["success"] for r in episodes),
                       goal_entry_rate=fmean(r["goal_entry_speed_mps"] is not None for r in episodes),
                       collision_rate=fmean(r["reason"] in COLLISIONS for r in episodes),
                       added_obstacle_hit_rate=fmean(r["obstacle_hit"] for r in episodes),
                       encounter_rate=fmean(r["active_steps"] > 0 for r in episodes),
                       mean_final_distance_m=fmean(r["final_goal_distance_m"] for r in episodes),
                       mean_return=fmean(r["return"] for r in episodes),
                       mean_travel_m=fmean(r["travel_m"] for r in episodes),
                       termination_counts=dict(Counter(r["reason"] for r in episodes)))
        if parking:
            summary["parking"] = summarize_parking(episodes)
        results[mode] = dict(summary=summary, episodes=episodes)
    settings = task.run_settings()
    settings["observation_frame"] = "episode_start_to_final_goal"
    return dict(task=settings, checkpoint=str(checkpoint.resolve()),
                opponent_from=str((opponent_from or checkpoint).resolve()) if opponent else None,
                limits=vars(limits), deterministic=True, results=results)
