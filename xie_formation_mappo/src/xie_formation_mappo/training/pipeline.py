"""Reward scalarization and staged training for formation navigation."""

from copy import deepcopy
import numpy as np
import yaml

from .evaluation import evaluate_policy, save_report
from .runner import make_run_directory, train


def train_curriculum(config, root, budgets, initial_policy=None):
    if len(budgets) not in (2, 3) or any(steps < 1 for steps in budgets):
        raise ValueError("A curriculum requires a positive budget for open, static and optionally mixed.")
    settings = config["training"]
    parent = (make_run_directory(root, settings["output_dir"], "curriculum_")
              if settings["output_dir"] is not None else None)
    phases = []
    modes = ("open", "static", "mixed")[:len(budgets)]
    for mode, steps in zip(modes, budgets, strict=True):
        phase = deepcopy(config)
        phase["environment"]["scenario"] = mode
        phase["training"]["timesteps"] = steps
        phase["training"]["output_dir"] = str(parent) if parent else None
        print(f"curriculum={mode} budget={steps}", flush=True)
        policy, out, summary = train(phase, root, initial_policy)
        initial_policy = policy.state_dict()
        phases.append({"scenario": mode, "run_dir": str(out) if out else None, **summary})
        if parent:
            save_report(parent / "curriculum_summary.json", phases)
    return phases


def search_weights(config, root, *, candidates, timesteps, episodes, first_seed, output_dir, diagnostic=False):
    if candidates < 1 or timesteps < 1 or episodes < 1:
        raise ValueError("Candidate, timestep and episode counts must be positive.")
    out = make_run_directory(root, output_dir, "weight_search_")
    rng = np.random.default_rng(config["training"]["seed"])
    draws = rng.random((candidates, 4))
    draws /= draws.sum(axis=1, keepdims=True)
    scores = []
    for i, weights in enumerate(draws):
        trial = deepcopy(config)
        trial["environment"].update(scenario="dynamic", dynamic_count=3, reward_weights=weights.tolist())
        trial["training"].update(timesteps=timesteps, output_dir=str(out / f"candidate_{i:02d}"))
        policy, directory, _ = train(trial, root)
        report = evaluate_policy(policy, trial, first_seed=first_seed, episodes=episodes)
        save_report(directory / "search_evaluation.json", report)
        scores.append({
            "candidate": i, "weights": weights.tolist(), "run_dir": str(directory),
            "satisfaction_rate": report["satisfaction_rate"],
            "collision_free_reach_rate": report["collision_free_reach_rate"],
            "collision_rate": report["collision_rate"],
        })
        save_report(out / "weight_search.json", {"candidates": scores, "first_seed": first_seed,
                                                "episodes": episodes, "per_candidate_timesteps": timesteps})
    best = max(scores, key=lambda row: (row["satisfaction_rate"], row["collision_free_reach_rate"],
                                       -row["collision_rate"], -row["candidate"]))
    selected = deepcopy(config)
    selected["environment"]["reward_weights"] = best["weights"]
    valid = best["satisfaction_rate"] > 0 and not diagnostic
    report = {"candidates": scores, "selected": best, "first_seed": first_seed, "episodes": episodes,
              "per_candidate_timesteps": timesteps,
              "selection_status": ("diagnostic" if diagnostic else "selected" if valid else "no_satisfying_candidate")}
    save_report(out / "weight_search.json", report)
    if valid or diagnostic:
        name = "smoke_selected_experiment.yaml" if diagnostic else "selected_experiment.yaml"
        (out / name).write_text(yaml.safe_dump(selected, sort_keys=False), encoding="utf-8")
        print(f"selected_config={out / name}", flush=True)
    print(f"selection_status={report['selection_status']}", flush=True)
    return out, report
