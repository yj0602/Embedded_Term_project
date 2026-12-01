"""Train the single-cube SAC policy and save a versioned simulation run."""

import argparse
from datetime import datetime
from pathlib import Path
import shutil
import time

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
import torch

from .action_control import DEFAULT_POLICY_CONFIG
from .inference import CONTRACT, SACInference
from .pipeline import DEFAULT_SAC_CONFIG, SOURCE_ROOT, SPAWN_MODES, load_config, make_environment, write_json
from .reward import PickPlaceReward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_SAC_CONFIG)
    parser.add_argument("--policy-config", type=Path, default=DEFAULT_POLICY_CONFIG)
    parser.add_argument("--reward-mode", choices=PickPlaceReward.MODES)
    parser.add_argument("--spawn-mode", choices=SPAWN_MODES)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    config = load_config(args.config)
    training = config["training"]
    steps = training["steps"] if args.steps is None else args.steps
    seed = training["seed"] if args.seed is None else args.seed
    if steps < 1 or args.threads < 1 or seed < 0:
        parser.error("steps and threads must be positive and seed must be nonnegative")
    torch.set_num_threads(args.threads)
    spawn_mode = args.spawn_mode or config["curriculum"]["mode"]
    fixed_spawn = config["curriculum"]["fixed_spawn"]
    run_dir = args.run_dir or SOURCE_ROOT / "outputs" / "pick_place" / "sac" / datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Run directory already exists: {run_dir}")
    policy_config = run_dir / "policy_control.yaml"
    shutil.copyfile(args.policy_config, policy_config)
    shutil.copyfile(args.config, run_dir / "sac_config.yaml")

    raw_env = make_environment(spawn_mode=spawn_mode, fixed_spawn=fixed_spawn,
                               reward_mode=args.reward_mode, policy_config_path=policy_config)
    with Monitor(raw_env, filename=str(run_dir / "training.monitor.csv"),
                 info_keywords=("is_success", "end_reason", "physics_time_s")) as env:
        raw = env.unwrapped
        reward_mode = raw.reward_function.mode
        write_json(run_dir / "run.json", {
            "contract": CONTRACT, "spawn_mode": spawn_mode, "fixed_spawn": fixed_spawn,
            "reward_mode": reward_mode, "steps_requested": steps, "seed": seed,
            "control_period_s": raw.control_period_s, "device": args.device, "threads": args.threads,
            "evaluation": config["evaluation"], "hardware_validated": False,
            "effective_joint_low_rad": raw.controller.low.tolist(),
            "effective_joint_high_rad": raw.controller.high.tolist(),
        })
        model = SAC(
            "MlpPolicy", env, device=args.device, seed=seed, verbose=1,
            learning_rate=training["learning_rate"], buffer_size=training["buffer_size"],
            learning_starts=training["learning_starts"], batch_size=training["batch_size"],
            gamma=training["gamma"], tau=training["tau"], ent_coef=training["ent_coef"],
            train_freq=training["train_freq"], gradient_steps=training["gradient_steps"],
            policy_kwargs={"net_arch": training["network_architecture"]},
            tensorboard_log=str(run_dir / "tensorboard"),
            # This task has a finite, observable clock. Do not bootstrap past its 30 s deadline.
            replay_buffer_kwargs={"handle_timeout_termination": False},
        )
        model.pick_place_contract = CONTRACT
        model.hardware_validated = False
        before = [parameter.detach().clone() for parameter in model.actor.parameters()]
        checkpoint = CheckpointCallback(
            save_freq=training["checkpoint_frequency"], save_path=str(run_dir / "checkpoints"),
            name_prefix="sac_pick_place",
        )
        started = time.monotonic()
        model.learn(total_timesteps=steps, callback=checkpoint, tb_log_name="sac_pick_place")
        elapsed = time.monotonic() - started
        actor_delta = max(float((parameter.detach() - initial).abs().max())
                          for parameter, initial in zip(model.actor.parameters(), before))
        path = run_dir / "policy_final.zip"
        model.save(path)
        obs, _ = env.reset(seed=config["evaluation"]["seed"])
        action, _ = model.predict(obs, deterministic=True)
        restored = SACInference(path, device=args.device).predict(obs)
        np.testing.assert_allclose(action, restored, rtol=0, atol=1e-7)
        write_json(run_dir / "observation_example.json", obs.tolist())
        write_json(run_dir / "metrics.json", {
            "steps_completed": model.num_timesteps, "replay_buffer_size": model.replay_buffer.size(),
            "gradient_updates": model._n_updates, "actor_max_weight_change": actor_delta,
            "training_seconds": elapsed, "loaded_action_max_abs_error": float(np.max(np.abs(action - restored))),
        })
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
