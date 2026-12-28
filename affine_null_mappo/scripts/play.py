"""Replay learned MAPPO actions in PyBullet or save a headless trajectory."""
import argparse
import importlib.util
from pathlib import Path

import pybullet as p
import torch

from _project import AFFINE_ROOT, ROOT
from affine_null_mappo.env import make_env
from affine_null_mappo.training import device_for, load_policy
from robot_rl.training.config import add_environment_arguments, experiment_from_args
from robot_rl.visualization.trajectory import TrajectoryRecorder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_environment_arguments(parser)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--leaders", help="Comma-separated zero-based cover indices, e.g. 0,1,4,5.")
    parser.add_argument("--randomize-leaders", action="store_true",
                        help="Randomly sample a minimum vertex cover each episode.")
    parser.add_argument("--headless", action="store_true", help="Save one trajectory without opening a window.")
    args = parser.parse_args()
    experiment = experiment_from_args(parser, args, ROOT / "configs/experiments/formation_mappo.yaml",
                                      model=args.checkpoint)
    environment = experiment.environment
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    try:
        policy = load_policy(args.checkpoint, device_for(args.device))
    except ValueError as exc:
        parser.error(str(exc))
    seed = experiment.training.seed
    recorder = TrajectoryRecorder(args.output_dir or args.checkpoint.parent / "play", seed)
    leader_indices = tuple(int(x) for x in args.leaders.split(",")) if args.leaders else None
    if leader_indices is None and not args.randomize_leaders:
        leader_indices = policy.leader_indices
        args.randomize_leaders = policy.randomize_leaders
    env = make_env(environment, render_mode=None if args.headless else "human",
                   randomize_leaders=args.randomize_leaders, leader_indices=leader_indices)
    reason = "Stopped"
    try:
        if args.headless:
            obs, _ = env.reset(seed=seed)
            recorder.start(env)
            for _ in range(environment.max_steps):
                action, _ = policy.predict(obs)
                obs, _, terminated, truncated, info = env.step(action)
                recorder.record(env.world.robot_states()[0])
                if terminated or truncated:
                    reason = info["reason"]
                    break
        else:
            spec = importlib.util.spec_from_file_location("affine_rl_viewer", AFFINE_ROOT / "scripts" / "play.py")
            viewer = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(viewer)
            viewer.run_viewer(env, seed, False, recorder, policy)
    except KeyboardInterrupt:
        pass
    except p.error:
        if p.isConnected(physicsClientId=env.physics_client_id):
            raise
    finally:
        env.close()
        output = recorder.save(reason)
        if output is not None:
            print(f"trajectory={output}", flush=True)


if __name__ == "__main__":
    main()
