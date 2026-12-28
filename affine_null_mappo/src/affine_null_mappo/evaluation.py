"""Evaluate persistence after the first successful parking decision."""
from robot_rl.training.evaluation import _run_episode


COLLISIONS = ("Crash_Obstacle", "Crash_Team", "Wall_Out")
PARKING_SECONDS = 5


def evaluate_episode(env, policy, seed, *, sample_actions=False, sustained_parking=False):
    row = _run_episode(env, policy, seed, sample_actions=sample_actions)
    row.update(robot_order=env.robot_order, leader_count=env.n_leaders,
               peak_leader_position_residual_m=env.peak_position,
               peak_leader_command_residual_mps=env.peak_residual,
               peak_follower_command_mps=env.peak_command,
               follower_saturations=env.clips, qp_failed_steps=env.failed_steps)
    if not sustained_parking:
        return row
    dt = env.task.physics_substeps * env.task.physics_time_step
    steps = round(PARKING_SECONDS / dt)
    parking = {"started": bool(row["success"]), "success": False, "steps": 0}
    if row["success"]:
        timeline = env.observe_parking(lambda obs: policy.predict(obs, deterministic=not sample_actions)[0], steps)
        metrics = {"max_speed_mps": "max_robot_speed", "max_goal_distance_m": "goal_distance",
                   "max_shape_error_m": "shape_error", "max_tracking_error_m": "formation_error"}
        parking.update({name: max(info[key] for info in timeline) for name, key in metrics.items()})
        parking.update(
            steps=len(timeline),
            collision=next((info["reason"] for info in timeline if info["reason"] in COLLISIONS), None),
            final_goal_distance_m=timeline[-1]["goal_distance"],
            final_shape_error_m=timeline[-1]["shape_error"],
        )
        parking["success"] = (
            parking["steps"] == steps and parking["collision"] is None
            and parking["max_speed_mps"] <= env._stop_speed
            and parking["max_goal_distance_m"] < env.task.goal_tolerance
            and parking["max_shape_error_m"] <= env.task.success_shape_error
            and parking["max_tracking_error_m"] <= env.task.success_tracking_error
        )
    row["parking"] = parking
    return row


def summarize_parking(episodes):
    started = [row["parking"] for row in episodes if row["parking"]["started"]]
    success = sum(row["success"] for row in started)
    return {
        "window_seconds": PARKING_SECONDS,
        "windows_started": len(started),
        "sustained_parking_rate": success / len(episodes),
        "sustained_parking_rate_given_first_success": success / len(started) if started else None,
        **{key: max((row[key] for row in started), default=None) for key in
           ("max_speed_mps", "max_goal_distance_m", "max_shape_error_m", "max_tracking_error_m")},
    }
