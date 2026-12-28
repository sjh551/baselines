"""RARL-style alternating, freshly sampled updates, with no replay between turns."""
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import tempfile
from time import perf_counter

import torch
from torch.utils.tensorboard import SummaryWriter
import yaml
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from affine_mappo.networks import SharedActor, CentralCritic
from affine_mappo.training import (CHECKPOINT_FORMAT, collect, device_for, initialize_actor,
                                   read_checkpoint, update)
from .arena import Match
from .opponent import Opponent, TeamTurns, collect_opponent, update_opponent


def save(path, actor, critic, optimizer, opponent, opponent_opt, env, steps, iteration, limits):
    stats = None
    if isinstance(env, VecNormalize):
        rms = env.ret_rms
        stats = [float(rms.mean), float(rms.var), float(rms.count)]
    # The top-level fields are exactly those read by the original MAPPO v2 loader.
    snapshot = dict(format=CHECKPOINT_FORMAT, actor=actor.state_dict(), critic=critic.state_dict(),
                    optimizer=optimizer.state_dict(), steps=steps, reward_stats=stats,
                    adversarial=dict(version=1, model=opponent.state_dict(), optimizer=opponent_opt.state_dict(),
                                     iteration=iteration, limits=asdict(limits)))
    temporary = path.with_suffix(".tmp")
    torch.save(snapshot, temporary)
    temporary.replace(path)


def opponent_state(snapshot):
    extra = snapshot.get("adversarial", {})
    if extra.get("version") != 1:
        raise ValueError("Expected a joint checkpoint. Use --init-from to import a plain MAPPO team.")
    return extra


def train(experiment, root, limits, *, resume=None, initialize=None):
    experiment.validate()
    cfg, ppo, task = experiment.training, experiment.ppo, experiment.environment
    count = cfg.num_envs
    budget = cfg.timesteps or cfg.obstacle_timesteps
    if budget % count or budget < 2:
        raise ValueError("Additional timesteps must be >= 2 and divisible by num_envs.")
    if task.stage != 2 or (task.followers and task.follower_control != "distributed"):
        raise ValueError("Expected a stage 2 task with distributed followers if enabled.")
    device = device_for(cfg.device)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    actor, critic = SharedActor().to(device), CentralCritic().to(device)
    opponent = Opponent().to(device)
    optimizer = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=ppo.learning_rate, eps=1e-5)
    opponent_opt = torch.optim.Adam(opponent.parameters(), lr=limits.learning_rate, eps=1e-5)
    steps = iteration = 0
    if resume or initialize:
        state = read_checkpoint(resume or initialize)
        initialize_actor(actor, state)
        critic.load_state_dict(state["critic"])
        if resume:
            extra = opponent_state(state)
            if extra["limits"] != asdict(limits):
                raise ValueError("Resume with the saved adversary settings, or use --init-from for a new run.")
            optimizer.load_state_dict(state["optimizer"])
            for group in optimizer.param_groups:
                group["lr"] = ppo.learning_rate
            opponent.load_state_dict(extra["model"])
            opponent_opt.load_state_dict(extra["optimizer"])
            steps, iteration = state["steps"], extra["iteration"]
    std = cfg.reset_action_std
    if std is None and not resume and task.parking:
        std = ppo.parking_action_std
    if std is not None:
        actor.reset_exploration(std)

    parent = root / cfg.output_dir
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="stage2_adv_", dir=parent))
    (out / "checkpoints").mkdir()
    (out / "experiment.yaml").write_text(yaml.safe_dump(asdict(experiment), sort_keys=False), encoding="utf-8")
    limits.save(out / "adversary.yaml")
    settings = dict(task.run_settings(), observation_frame="episode_start_to_final_goal", initial_steps=steps,
                    initial_iteration=iteration, device=str(device), num_envs=count, adversary=asdict(limits),
                    resume_from=str(resume) if resume else None, init_from=str(initialize) if initialize else None)
    (out / "run_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"run_dir={out}", flush=True)
    factories = [partial(Match, task, limits)] * count
    env = DummyVecEnv(factories) if count == 1 else SubprocVecEnv(factories, start_method="spawn")
    try:
        if ppo.normalize_reward:
            env = VecNormalize(env, norm_obs=False, gamma=ppo.gamma, clip_reward=float("inf"))
            if resume and state["reward_stats"] is not None:
                env.ret_rms.mean, env.ret_rms.var, env.ret_rms.count = state["reward_stats"]
        env.seed(cfg.seed + steps)
        obs = env.reset()
        stop = steps + budget
        save_at = (steps // cfg.checkpoint_steps + 1) * cfg.checkpoint_steps
        start = perf_counter()
        with SummaryWriter(str(out / "tensorboard")) as writer:
            while steps < stop:
                ticks = min((ppo.rollout_steps + count - 1) // count, (stop - steps) // count)
                if iteration % (limits.team_rollouts + 1) < limits.team_rollouts:
                    role = "team"
                    turns = TeamTurns(env, obs, opponent, device)
                    obs, batch, completed, logs = collect(turns, obs, actor, critic, ticks, device, ppo.gamma)
                    logs.update(update(actor, critic, optimizer, batch, ppo, ppo.ent_coef, device))
                    logs.update(active_samples=turns.in_range, obstacle_hits=turns.hits)
                else:
                    role = "opponent"
                    obs, batch, completed, logs = collect_opponent(env, obs, actor, opponent, ticks, device, ppo.gamma)
                    logs.update(update_opponent(opponent, opponent_opt, batch, ppo, limits))
                steps += ticks * count
                iteration += 1
                if completed:
                    logs["team_success_rate"] = sum(i["is_success"] for i in completed) / len(completed)
                    logs["moving_hit_rate"] = sum(i["obstacle_hit"] for i in completed) / len(completed)
                for name, value in logs.items():
                    writer.add_scalar(role + "/" + name, value, steps)
                fps = round((steps - settings["initial_steps"]) / (perf_counter() - start), 1)
                print(json.dumps(dict(steps=steps, role=role, fps=fps, **logs)), flush=True)
                if steps >= save_at:
                    path = out / "checkpoints" / f"mappo_{steps}_steps.pt"
                    save(path, actor, critic, optimizer, opponent, opponent_opt, env, steps, iteration, limits)
                    save_at = (steps // cfg.checkpoint_steps + 1) * cfg.checkpoint_steps
        path = out / "formation_mappo.pt"
        save(path, actor, critic, optimizer, opponent, opponent_opt, env, steps, iteration, limits)
        print(f"checkpoint={path}", flush=True)
        return path
    finally:
        env.close()
