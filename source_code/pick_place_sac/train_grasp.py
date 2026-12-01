"""Train stage-gated SAC from the stock ready pose, using separate development seeds."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import shutil
from time import monotonic

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
import torch

from .episode_metrics import EpisodeMetrics
from .grasp_curriculum import GraspCurriculumEnv, Promotion
from .inference import CONTRACT, SACInference
from .pipeline import control_digest, load_config, make_environment, write_json
from .training_log import append_csv


GATES = ("approach", "alignment", "grasp", "lift")


def stage_env(number, config, profile):
    base = make_environment(spawn_mode="random", fixed_spawn=config["fixed_spawn"],
                            reward_mode="shaped", policy_config_path=profile)
    return GraspCurriculumEnv(base, number, config)


def one_episode(policy, env, seed, deterministic):
    obs, _ = env.reset(seed=seed)
    stats = EpisodeMetrics()
    saturated = 0
    while True:
        action, _ = policy.predict(obs, deterministic=deterministic)
        obs, reward, done, cut, info = env.step(action)
        stats.update(reward, info)
        saturated += np.count_nonzero(np.abs(action[:5]) >= 0.95)
        if done or cut:
            return {
                "seed": seed, "deterministic": deterministic, "stage": env.number,
                "stage_success": info["stage_success"], "stage_end": info["stage_end"],
                "official_success": bool(info["is_success"]), "physics_time_s": info["physics_time_s"],
                "closest_pregrasp_m": info["closest_pregrasp_m"], "best_pose_error_m": info["best_pose_error_m"],
                "saturation_rate": saturated / (5 * stats.steps),
                **info["stage_metrics"], **stats.row(info),
            }


def validate(policy, env, evaluation):
    seed, trials = evaluation["first_seed"], evaluation["trials_per_mode"]
    rows = []
    # Evaluation should not change the learner's stochastic action sequence.
    with torch.random.fork_rng():
        for deterministic in (True, False):
            for offset in range(trials):
                trial_seed = seed + offset
                torch.manual_seed(trial_seed)
                row = one_episode(policy, env, trial_seed, deterministic)
                row["collision_rate"] = row["interference_steps"] / row["steps"]
                row["pass"] = (
                    row["stage_success"] and row["collision_rate"] <= evaluation["max_collision_rate"]
                    and row["ik_rejection_rate"] <= evaluation["max_ik_rejection_rate"]
                )
                rows.append(row)
    count = len(rows)
    summary = {
        "stage": env.number, "episodes": count,
        "pass_fraction": sum(row["pass"] for row in rows) / count,
        "deterministic_pass": all(row["pass"] for row in rows if row["deterministic"]),
        "stage_success_rate": sum(row["stage_success"] for row in rows) / count,
        **{f"{key}_rate": sum(row[key] for row in rows) / count for key in GATES},
        **{f"mean_{key}": float(np.mean([row[key] for row in rows])) for key in (
            "closest_pregrasp_m", "best_pose_error_m", "ik_rejection_rate",
            "collision_rate", "saturation_rate", "return", "steps", "physics_time_s",
        )},
    }
    return summary, rows


class EpisodeLog(BaseCallback):
    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.metrics = EpisodeMetrics()

    def reset_episode(self):
        self.metrics = EpisodeMetrics()

    def _on_step(self):
        info = self.locals["infos"][0]
        self.metrics.update(float(self.locals["rewards"][0]), info)
        if self.locals["dones"][0]:
            append_csv(self.folder / "training_episodes.csv", {
                "timesteps": self.num_timesteps, "stage": info["stage"], "stage_end": info["stage_end"],
                "stage_success": info["stage_success"], "physics_time_s": info["physics_time_s"],
                "closest_pregrasp_m": info["closest_pregrasp_m"], **info["stage_metrics"], **self.metrics.row(info),
            })
            self.reset_episode()
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("grasp_curriculum.yaml"))
    parser.add_argument("--policy-config", type=Path, default=Path("policy_control_training.yaml"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--evaluate-run", type=Path, help="compare a saved policy using the chosen development stage")
    parser.add_argument("--stage", type=int, choices=range(1, 7), default=1, help="stage for --evaluate-run")
    parser.add_argument("--policy", type=Path, help="override ZIP for --evaluate-run")
    args = parser.parse_args()
    config = load_config(args.config)
    training, evaluation = config["training"], config["evaluation"]
    if evaluation["first_seed"] < 1000:
        parser.error("Development seeds must be at least 1000")
    torch.set_num_threads(1)
    if args.evaluate_run:
        args.run_dir.mkdir(parents=True, exist_ok=False)
        profile = args.evaluate_run / "policy_control.yaml"
        policy = SACInference(args.policy or args.evaluate_run / "policy_best.zip")
        policy.verify_control_profile(control_digest(profile))
        with stage_env(args.stage, config, profile) as env:
            summary, rows = validate(policy.model, env, evaluation)
        write_json(args.run_dir / "summary.json", summary)
        for row in rows:
            append_csv(args.run_dir / "episodes.csv", row)
        print(json.dumps(summary), flush=True)
        return
    budget = training["steps"] if args.steps is None else args.steps
    seed = training["seed"] if args.seed is None else args.seed
    frequency, interval = training["train_freq"], training["eval_interval_steps"]
    if budget < 1 or budget % frequency or interval % frequency:
        parser.error("Steps and evaluation interval must be positive multiples of train_freq")
    folder = args.run_dir
    folder.mkdir(parents=True, exist_ok=False)
    profile = folder / "policy_control.yaml"
    shutil.copyfile(args.policy_config, profile)
    shutil.copyfile(args.config, folder / "grasp_curriculum.yaml")
    digest = control_digest(profile)
    source = Path(__file__).parent
    source_digest = sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in sorted(source.glob("*.py")))).hexdigest()
    logger = EpisodeLog(folder)
    checkpoint = CheckpointCallback(save_freq=training["checkpoint_interval_steps"],
                                    save_path=str(folder / "checkpoints"), name_prefix="grasp_sac")
    stage = highest = 1
    stop = "budget_complete"
    model = None
    started = monotonic()
    try:
        while stage <= 6 and (model is None or model.num_timesteps < budget):
            with ExitStack() as stack:
                env = stack.enter_context(stage_env(stage, config, profile))
                check_env = stack.enter_context(stage_env(stage, config, profile))
                if model is None:
                    raw = env.unwrapped
                    write_json(folder / "run.json", {
                        "contract": CONTRACT, "spawn_mode": "fixed", "fixed_spawn": config["fixed_spawn"],
                        "reward_mode": "shaped", "seed": seed, "steps_requested": budget, "hardware_validated": False,
                        "evaluation": {"seed": evaluation["first_seed"], "episodes": evaluation["trials_per_mode"]},
                        "control_period_s": raw.control_period_s, "command_latency_s": raw.command_latency_s,
                        "effective_joint_low_rad": raw.controller.low.tolist(),
                        "effective_joint_high_rad": raw.controller.high.tolist(),
                        "effective_xyz_step_m": raw.controller.xyz_scale.tolist(),
                        "effective_joint_step_rad": raw.controller.max_step.tolist(),
                        "controller_config_sha256": digest, "source_sha256": source_digest,
                    })
                    model = SAC(
                        "MlpPolicy", env, device="cpu", seed=seed, verbose=0,
                        learning_rate=training["learning_rate"], gamma=training["gamma"],
                        buffer_size=training["buffer_size"], learning_starts=training["initial_random_steps"],
                        batch_size=training["batch_size"], train_freq=frequency,
                        gradient_steps=training["gradient_steps"], ent_coef="auto_0.1",
                        policy_kwargs={"net_arch": training["hidden_units"]},
                        tensorboard_log=str(folder / "tensorboard"),
                        replay_buffer_kwargs={"handle_timeout_termination": False},
                    )
                    model.pick_place_contract = CONTRACT
                    model.pick_place_control_sha256 = digest
                    model.pick_place_source_sha256 = source_digest
                    model.hardware_validated = False
                else:
                    model.set_env(env, force_reset=True)
                    model.replay_buffer.reset()
                    logger.reset_episode()
                highest = stage
                model.grasp_curriculum_stage = stage
                gate = Promotion(evaluation["pass_fraction"], evaluation["confirmations"])
                best = None
                stale = 0
                while model.num_timesteps < budget:
                    model.learn(min(interval, budget - model.num_timesteps), reset_num_timesteps=False,
                                callback=CallbackList([logger, checkpoint]), tb_log_name="grasp_sac")
                    summary, rows = validate(model, check_env, evaluation)
                    step = model.num_timesteps
                    promoted = gate.observe(summary["deterministic_pass"], summary["pass_fraction"])
                    record = {"timesteps": step, "updates": model._n_updates, "wall_s": monotonic() - started,
                              **summary, "confirmations": gate.qualified, "promoted": promoted}
                    append_csv(folder / "development_history.csv", record)
                    for row in rows:
                        append_csv(folder / f"stage_{stage}_development.csv", {"timesteps": step, **row})
                    score = (summary["pass_fraction"], summary["stage_success_rate"],
                             -int(summary["mean_best_pose_error_m"] / 0.002))
                    if best is None or score > best:
                        best, stale = score, 0
                        model.save(folder / f"stage_{stage}_best.zip")
                        write_json(folder / f"stage_{stage}_best.json", record)
                    else:
                        stale += 1
                    print(json.dumps(record), flush=True)
                    if promoted:
                        model.save(folder / f"stage_{stage}_passed.zip")
                        stage += 1
                        if stage == 7:
                            stop = "all_development_stages_passed"
                        break
                    if stale >= training["max_stale_evaluations"]:
                        stop = "development_plateau"
                        break
                if stop == "development_plateau" or model.num_timesteps >= budget:
                    break
        model.save(folder / "policy_final.zip")
        selected = folder / f"stage_{highest}_best.zip"
        shutil.copyfile(selected, folder / "policy_best.zip")
        sample = stage_env(highest, config, profile)
        with sample:
            obs, _ = sample.reset(seed=evaluation["first_seed"])
        loaded = SACInference(folder / "policy_final.zip")
        expected, _ = model.predict(obs, deterministic=True)
        np.testing.assert_array_equal(loaded.predict(obs), expected)
        write_json(folder / "observation_example.json", obs.tolist())
        write_json(folder / "metrics.json", {
            "highest_stage_trained": highest, "stages_passed": stage - 1, "stop_reason": stop,
            "steps_completed": model.num_timesteps, "gradient_updates": model._n_updates,
            "training_and_evaluation_wall_s": monotonic() - started,
            "official_seeds_used": False, "hardware_validated": False,
        })
    except (Exception, KeyboardInterrupt):
        if model is not None:
            model.save(folder / "policy_interrupted.zip")
        raise


if __name__ == "__main__":
    main()
