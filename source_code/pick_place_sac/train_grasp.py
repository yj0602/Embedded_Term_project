"""Train stage-gated SAC from the stock ready pose, using separate development seeds."""

import argparse
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import pickle
import shutil
from time import monotonic

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import torch
import yaml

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
            # A fixed spawn repeats the same deterministic rollout, so run it once.
            for offset in range(1 if deterministic and env.number < 5 else trials):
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
        self.metrics = {}

    def reset_episodes(self):
        self.metrics = {}

    def _on_step(self):
        for index, info in enumerate(self.locals["infos"]):
            metrics = self.metrics.setdefault(index, EpisodeMetrics())
            metrics.update(float(self.locals["rewards"][index]), info)
            if self.locals["dones"][index]:
                append_csv(self.folder / "training_episodes.csv", {
                    "timesteps": self.num_timesteps, "worker": index,
                    "stage": info["stage"], "stage_end": info["stage_end"],
                    "stage_success": info["stage_success"], "physics_time_s": info["physics_time_s"],
                    "closest_pregrasp_m": info["closest_pregrasp_m"], **info["stage_metrics"], **metrics.row(info),
                })
                self.metrics[index] = EpisodeMetrics()
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="defaults to grasp_curriculum.yaml or the resumed run")
    parser.add_argument("--policy-config", type=Path, default=Path("policy_control_training.yaml"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, help="parallel simulators, overriding the configuration")
    parser.add_argument("--control-period-s", type=float, help="experimental cadence recorded in the run profile")
    parser.add_argument("--resume", type=Path, help="continue a run folder in a new --run-dir, for --steps more transitions")
    parser.add_argument("--evaluate-run", type=Path, help="compare a saved policy using the chosen development stage")
    parser.add_argument("--stage", type=int, choices=range(1, 7), help="stage for --evaluate-run, or for --resume with --policy")
    parser.add_argument("--policy", type=Path, help="override the ZIP for --evaluate-run or --resume")
    args = parser.parse_args()
    if not args.evaluate_run and bool(args.policy) != bool(args.stage):
        parser.error("Give both --policy and --stage to resume from another archive")
    if args.policy and not (args.evaluate_run or args.resume):
        parser.error("--policy needs --evaluate-run or --resume")
    torch.set_num_threads(1)
    if args.evaluate_run:
        args.run_dir.mkdir(parents=True, exist_ok=False)
        config = load_config(args.config or Path("grasp_curriculum.yaml"))
        evaluation = config["evaluation"]
        profile = args.evaluate_run / "policy_control.yaml"
        policy = SACInference(args.policy or args.evaluate_run / "policy_best.zip")
        policy.verify_control_profile(control_digest(profile))
        with stage_env(args.stage or 1, config, profile) as env:
            summary, rows = validate(policy.model, env, evaluation)
        write_json(args.run_dir / "summary.json", summary)
        for row in rows:
            append_csv(args.run_dir / "episodes.csv", row)
        print(json.dumps(summary), flush=True)
        return
    train(args, parser)


def prepare(args, parser):
    """Create the run folder and return everything fixed for its duration."""
    folder = args.run_dir
    source = args.resume
    state = None
    if source:
        state = json.loads((source / "state.json").read_text(encoding="utf-8"))
        if args.policy:
            state.update(stage=args.stage, promoted=True, confirmations=0)
        if state["stage"] > 6:
            parser.error("Every development stage has already passed")
    config_path = args.config or (source / "grasp_curriculum.yaml" if source else Path("grasp_curriculum.yaml"))
    profile_path = source / "policy_control.yaml" if source else args.policy_config
    config = load_config(config_path)
    training = config["training"]
    if config["evaluation"]["first_seed"] < 1000:
        parser.error("Development seeds must be at least 1000")
    if args.workers is not None:
        training["workers"] = args.workers
    workers, frequency, interval = training.get("workers", 1), training["train_freq"], training["eval_interval_steps"]
    budget = training["steps"] if args.steps is None else args.steps
    if workers < 1 or budget < 1 or interval < workers * frequency:
        parser.error("Use at least one worker and an evaluation interval covering one rollout")
    if source and args.control_period_s is not None:
        parser.error("A resumed policy keeps its control period")
    folder.mkdir(parents=True, exist_ok=False)
    profile = folder / "policy_control.yaml"
    if args.control_period_s is None:
        shutil.copyfile(profile_path, profile)
    else:
        values = load_config(profile_path)
        values["control_period_s"] = args.control_period_s
        profile.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")
    (folder / "grasp_curriculum.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return folder, config, profile, state, budget


def make_vector_env(workers, stage, config, profile):
    functions = [partial(stage_env, stage, config, profile) for _ in range(workers)]
    # Processes keep MuJoCo, IK and the detector off the learner's core.
    return DummyVecEnv(functions) if workers == 1 else SubprocVecEnv(functions, start_method="spawn")


def build_model(env, training, seed, folder, dt):
    gamma = training["gamma"] if "gamma" in training else float(np.exp(-dt / training["discount_time_s"]))
    return SAC(
        "MlpPolicy", env, device="cpu", seed=seed, verbose=0,
        learning_rate=training["learning_rate"], gamma=gamma, buffer_size=training["buffer_size"],
        learning_starts=training["initial_random_steps"], batch_size=training["batch_size"],
        train_freq=training["train_freq"], gradient_steps=training["gradient_steps"],
        ent_coef="auto_0.1", target_entropy=training.get("target_entropy", "auto"),
        use_sde=training.get("use_sde", False), sde_sample_freq=training.get("sde_sample_freq", -1),
        policy_kwargs={"net_arch": training["hidden_units"]}, tensorboard_log=str(folder / "tensorboard"),
    )


def save_state(folder, model, record):
    """One resumable snapshot. Each file is replaced only after its new copy is complete."""
    for name, write in (
        ("policy_resume.zip", model.save),
        ("replay_resume.pkl", lambda path: path.write_bytes(pickle.dumps(model.replay_buffer, protocol=4))),
        ("state.json", lambda path: write_json(path, record)),
    ):
        temporary = folder / f"tmp_{name}"
        write(temporary)
        temporary.replace(folder / name)


def train(args, parser):
    folder, config, profile, state, budget = prepare(args, parser)
    training, evaluation = config["training"], config["evaluation"]
    seed = training["seed"] if args.seed is None else args.seed
    workers, interval = training.get("workers", 1), training["eval_interval_steps"]
    digest = control_digest(profile)
    source = Path(__file__).parent
    source_digest = sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in sorted(source.glob("*.py")))).hexdigest()
    logger = EpisodeLog(folder)
    checkpoint = CheckpointCallback(save_freq=max(1, training["checkpoint_interval_steps"] // workers),
                                    save_path=str(folder / "checkpoints"), name_prefix="grasp_sac")
    stage = highest = state["stage"] if state else 1
    stop = "budget_complete"
    model = None
    started = monotonic()
    try:
        with ExitStack() as stack:
            check_env = stack.enter_context(stage_env(stage, config, profile))
            raw = check_env.unwrapped
            write_json(folder / "run.json", {
                "contract": CONTRACT, "spawn_mode": "fixed", "fixed_spawn": config["fixed_spawn"],
                "reward_mode": "shaped", "seed": seed, "steps_requested": budget, "hardware_validated": False,
                "workers": workers, "resumed_from": args.resume.name if state else None,
                "resumed_timesteps": state["timesteps"] if state else 0, "first_stage": stage,
                "evaluation": {"seed": evaluation["first_seed"], "episodes": evaluation["trials_per_mode"]},
                "control_period_s": raw.control_period_s, "command_latency_s": raw.command_latency_s,
                "effective_joint_low_rad": raw.controller.low.tolist(),
                "effective_joint_high_rad": raw.controller.high.tolist(),
                "effective_xyz_step_m": raw.controller.xyz_scale.tolist(),
                "effective_joint_step_rad": raw.controller.max_step.tolist(),
                "controller_config_sha256": digest, "source_sha256": source_digest,
            })
            env = make_vector_env(workers, stage, config, profile)
            stack.callback(env.close)
            if state:
                model = SAC.load(args.policy or args.resume / "policy_resume.zip", env=env, device="cpu")
                # Optimizer settings may follow a revised configuration. Network shapes cannot.
                model.gradient_steps, model.batch_size = training["gradient_steps"], training["batch_size"]
                if model.pick_place_control_sha256 != digest:
                    raise ValueError("The resumed policy uses a different control profile")
                model.tensorboard_log = str(folder / "tensorboard")
                # A promoted stage starts with fresh transitions, and a changed worker
                # count needs a differently shaped buffer.
                if not state["promoted"]:
                    buffer = pickle.loads((args.resume / "replay_resume.pkl").read_bytes())
                    if buffer.n_envs == workers:
                        model.replay_buffer = buffer
            else:
                model = build_model(env, training, seed, folder, raw.control_period_s)
                model.pick_place_contract = CONTRACT
                model.pick_place_control_sha256 = digest
                model.hardware_validated = False
            model.pick_place_source_sha256 = source_digest
            limit = model.num_timesteps + budget
            learn = partial(model.learn, reset_num_timesteps=False, callback=CallbackList([logger, checkpoint]),
                            tb_log_name="grasp_sac")
            needs_warmup = bool(state) and (state["promoted"] or model.replay_buffer.size() == 0)
            while stage <= 6 and model.num_timesteps < limit:
                highest = stage
                check_env.set_stage(stage)
                env.env_method("set_stage", stage)
                model.set_env(env, force_reset=True)
                logger.reset_episodes()
                model.grasp_curriculum_stage = stage
                if needs_warmup:
                    # Rewards differ between stages. Refill with the current policy before updating it.
                    model.replay_buffer.reset()
                    updates, model.gradient_steps = model.gradient_steps, 0
                    learn(min(training.get("stage_warmup_steps", workers), limit - model.num_timesteps))
                    model.gradient_steps = updates
                    if "stage_entropy_coefficient" in training:
                        with torch.no_grad():
                            model.log_ent_coef.fill_(float(np.log(training["stage_entropy_coefficient"])))
                gate = Promotion(evaluation["pass_fraction"], evaluation["confirmations"])
                best = None
                stale = 0
                if state and state["stage"] == stage:
                    gate.qualified = state["confirmations"]
                while model.num_timesteps < limit:
                    learn(min(interval, limit - model.num_timesteps))
                    summary, rows = validate(model, check_env, evaluation)
                    step = model.num_timesteps
                    promoted = gate.observe(summary["deterministic_pass"], summary["pass_fraction"])
                    record = {"timesteps": step, "updates": model._n_updates, "wall_s": monotonic() - started,
                              **summary, "confirmations": gate.qualified, "promoted": promoted,
                              "entropy_coefficient": float(torch.exp(model.log_ent_coef.detach()))}
                    append_csv(folder / "development_history.csv", record)
                    for row in rows:
                        append_csv(folder / f"stage_{stage}_development.csv", {"timesteps": step, **row})
                    score = (summary["pass_fraction"], summary["stage_success_rate"], summary["lift_rate"],
                             summary["grasp_rate"], summary["alignment_rate"],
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
                    save_state(folder, model, {"stage": stage, "timesteps": step, "promoted": promoted,
                                               "confirmations": 0 if promoted else gate.qualified})
                    if promoted:
                        needs_warmup = True
                        if stage == 7:
                            stop = "all_development_stages_passed"
                        break
                    if stale >= training["max_stale_evaluations"]:
                        stop = "development_plateau"
                        break
                if stop == "development_plateau":
                    break
        model.save(folder / "policy_final.zip")
        selected = folder / f"stage_{highest}_best.zip"
        shutil.copyfile(selected if selected.is_file() else folder / "policy_final.zip", folder / "policy_best.zip")
        with stage_env(highest, config, profile) as sample:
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
