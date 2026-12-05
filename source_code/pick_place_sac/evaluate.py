"""Evaluate a saved SAC policy deterministically in simulation."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .episode_metrics import EpisodeMetrics, summarize_episodes
from .inference import SACInference
from .pipeline import control_digest, make_environment, write_json
from .reward import PickPlaceReward


def evaluate_model(policy, env, *, episodes, seed):
    rows = []
    raw = env.unwrapped
    for episode_seed in range(seed, seed + episodes):
        obs, _ = env.reset(seed=episode_seed)
        initial, _ = raw._state()
        terminated = truncated = False
        metrics = EpisodeMetrics()
        while not (terminated or truncated):
            obs, reward, terminated, truncated, info = env.step(policy.predict(obs))
            metrics.update(reward, info)
        cube = info["placement"]["cube_center_m"]
        rows.append({
            "seed": episode_seed, "success": info["is_success"], "failure": info["is_failure"],
            "truncated": truncated, "end_reason": info["end_reason"],
            "physics_time_s": info["physics_time_s"], "start_x_m": initial[0], "start_y_m": initial[1],
            "start_yaw_rad": initial[3], "final_x_m": cube[0], "final_y_m": cube[1],
            "final_distance_m": float(np.linalg.norm(cube[:2] - raw.target_center_xy_m)),
            **metrics.row(info),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--policy", type=Path, help="defaults to policy_final.zip in the run directory")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--spawn-mode", choices=("fixed", "random"))
    parser.add_argument("--reward-mode", choices=PickPlaceReward.MODES)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    run = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))
    mode = args.spawn_mode or ("random" if run["spawn_mode"] == "curriculum" else run["spawn_mode"])
    reward_mode = args.reward_mode or run["reward_mode"]
    seed = run["evaluation"]["seed"] if args.seed is None else args.seed
    episodes = run["evaluation"]["episodes"] if args.episodes is None else args.episodes
    if episodes < 1 or seed < 0:
        parser.error("episodes must be positive and seed must be nonnegative")
    out = args.output_dir or args.run_dir / f"evaluation_{mode}_{reward_mode}"
    if out.exists():
        parser.error(f"Evaluation directory already exists: {out}")

    torch.set_num_threads(1)
    policy_path = args.policy or args.run_dir / "policy_final.zip"
    policy = SACInference(policy_path)
    policy.verify_control_profile(control_digest(args.run_dir / "policy_control.yaml"))
    with make_environment(spawn_mode=mode, fixed_spawn=run["fixed_spawn"], reward_mode=reward_mode,
                          policy_config_path=args.run_dir / "policy_control.yaml") as env:
        rows = evaluate_model(policy, env, episodes=episodes, seed=seed)
    summary = {
        "deterministic": True, "spawn_mode": mode, "reward_mode": reward_mode,
        "policy": str(policy_path.resolve()), "episodes": episodes, "first_seed": seed,
        "failures": sum(row["failure"] for row in rows),
        "timeouts": sum(row["truncated"] for row in rows),
        "mean_final_distance_m": float(np.mean([row["final_distance_m"] for row in rows])),
        **summarize_episodes(rows),
    }
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "evaluation_summary.json", summary)
    with (out / "evaluation_episodes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
