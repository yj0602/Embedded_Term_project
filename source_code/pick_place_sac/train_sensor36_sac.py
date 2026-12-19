"""Train, resume or evaluate pure SB3 SAC policies in the Sensor36 simulator."""

import argparse
from contextlib import closing
from dataclasses import asdict
from functools import partial
import json
from math import lcm
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from .episode_metrics import LoggedEpisodes
from .improved_reward import EXPLORATION_VERSION, TERMS as IMPROVED_TERMS, VERSION as IMPROVED_VERSION
from .pipeline import write_json
from .policy_adapter import PolicyAdapter, export_bundle, file_sha256
from .sensor36 import BASIC_TERMS, CAPS, CONTRACT, NET, Profile, make_env, rollout, summarize
from .sensor36_curriculum import STAGES
from .training_log import TrainingLog


TRAINING = dict(learning_rate=3e-4, buffer_size=100_000, learning_starts=1000,
                batch_size=256, gamma=.998, tau=.005, ent_coef="auto_0.1",
                train_freq=4, gradient_steps=1,
                replay_buffer_kwargs={"handle_timeout_termination": False})
REWARDS = {"basic": ("sensor36-basic-v1", BASIC_TERMS), "improved": (IMPROVED_VERSION, IMPROVED_TERMS),
           "improved_v2": (EXPLORATION_VERSION, IMPROVED_TERMS)}
CHECKPOINT_FORMAT = "sensor36-sb3-checkpoint-v2"
LEGACY_FORMAT = "sensor36-sb3-checkpoint-v1"
EXPERIENCE_FLAGS = ("aligned", "grasped", "steady_grasp", "lifted", "is_success")
DEVELOPMENT_SEED = 22000
SEED_LIMIT = 2**32


def parallel_settings(n_envs):
    # One vector step adds n_envs transitions. Use the smallest rollout that
    # permits integer updates at the original one-update-per-four-transitions rate.
    batch = lcm(n_envs, TRAINING["train_freq"])
    warmup = ceil_to_batch(TRAINING["learning_starts"], batch)
    settings = dict(TRAINING, train_freq=batch // n_envs, learning_starts=warmup,
                    gradient_steps=batch // TRAINING["train_freq"] * TRAINING["gradient_steps"])
    return settings, batch


def ceil_to_batch(steps, batch):
    return (steps + batch - 1) // batch * batch


class WorkerEpisodes(LoggedEpisodes):
    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        if seed is not None:
            self.action_space.seed(seed)
        info["worker_seed"] = int(self.unwrapped.np_random_seed)
        info["initial_qpos_rad"] = self.unwrapped.controller.joint_positions().tolist()
        return obs, info


def make_worker(control, calibration, reward, stage, run_dir, rank):
    raw = make_env(control, calibration, reward=reward, training_stage=stage)
    filename = "training.monitor.csv" if rank is None else f"training.worker_{rank:02d}.monitor.csv"
    return Monitor(WorkerEpisodes(raw, "random"), filename=str(run_dir / filename),
                   info_keywords=("is_success", "end_reason", "physics_time_s"))


def make_training_env(args):
    workers = [partial(make_worker, args.control, args.calibration, args.reward, args.stage, args.run_dir,
                       rank if args.n_envs > 1 else None) for rank in range(args.n_envs)]
    return SubprocVecEnv(workers, start_method="spawn") if args.n_envs > 1 else DummyVecEnv(workers)


class Sensor36TrainingLog(TrainingLog):
    def __init__(self, run_dir, mode, worker_seeds, run):
        super().__init__(run_dir, {})
        self.mode = mode
        self.run = run
        self.terms = set(REWARDS[mode][1])
        self.max_reward_error = 0.
        self.initial_resets = []
        self.seen = [set() for _ in worker_seeds]
        self.workers = [
            dict(worker=rank, worker_seed=seed, transitions=0, completed_episodes=0,
                 bilateral_transitions=0, loaded_physics_ticks=0,
                 **{f"episodes_with_{key}": 0 for key in EXPERIENCE_FLAGS})
            for rank, seed in enumerate(worker_seeds)
        ]

    def _on_training_start(self):
        if self.initial_resets:
            return
        super()._on_training_start()
        self.initial_resets = list(self.training_env.reset_infos)
        observations = self.model._last_obs
        for worker, obs, info in zip(self.workers, observations, self.initial_resets, strict=True):
            if (not self.training_env.observation_space.contains(obs) or info["cube_other_contacts"]
                    or info["worker_seed"] != worker["worker_seed"] or info["reward_mode"] != self.mode):
                raise RuntimeError(f"Unexpected initial observation, contact, seed or reward for worker {worker['worker']}")
        write_json(self.run_dir / "run.json", dict(**self.run, initial_spawn=self.initial_resets[0]["initial_spawn"],
                                                   worker_initial_resets=self.initial_resets))

    def _on_step(self):
        for worker, seen, info, observed, done in zip(
                self.workers, self.seen, self.locals["infos"], self.locals["rewards"], self.locals["dones"], strict=True):
            terms = info["reward_terms"]
            reward = sum(terms.values())
            if (info["reward_mode"] != self.mode or set(terms) != self.terms
                    or not np.isclose(observed, reward, rtol=1e-6, atol=1e-7)):
                raise RuntimeError(f"Unexpected {self.mode} reward at step {self.num_timesteps}, worker {worker['worker']}")
            self.max_reward_error = max(self.max_reward_error, abs(reward - float(observed)))
            worker["transitions"] += 1
            worker["bilateral_transitions"] += bool(info["bilateral_physics_ticks"])
            worker["loaded_physics_ticks"] += int(info["loaded_physics_ticks"])
            for key in EXPERIENCE_FLAGS:
                if info[key] and key not in seen:
                    worker[f"episodes_with_{key}"] += 1
                    seen.add(key)
            if done:
                worker["completed_episodes"] += 1
                info["task_metrics"].update(worker=worker["worker"], worker_seed=worker["worker_seed"],
                                            aligned=bool(info["aligned"]), steady_grasp=bool(info["steady_grasp"]))
                seen.clear()
        if self.num_timesteps // 1000 > (self.num_timesteps - len(self.workers)) // 1000:
            print(f"Collected {self.num_timesteps} transitions", flush=True)
        return super()._on_step()

    def evidence(self):
        return {key: sum(worker[key] for worker in self.workers)
                for key in self.workers[0] if key not in ("worker", "worker_seed")}


def max_parameter_change(network, before):
    return max(float((param.detach() - old).abs().max())
               for param, old in zip(network.parameters(), before, strict=True))


def evaluate_adapter(model, env, path, seeds):
    adapter = PolicyAdapter(path)
    if adapter.kind != "sensor36":
        raise RuntimeError("Saved model was not recognized by the Sensor36 adapter")

    class CheckedPolicy:
        max_error = 0.

        def predict(self, obs36, *, deterministic):
            reference, _ = model.predict(obs36, deterministic=deterministic)
            adapted = adapter.predict(env.sensor())
            error = float(np.max(np.abs(reference - adapted)))
            self.max_error = max(self.max_error, error)
            np.testing.assert_allclose(reference, adapted, rtol=0., atol=1e-6)
            return adapted, None

    checked = CheckedPolicy()
    rows = []
    for seed in seeds:
        adapter.reset()
        rows.append(rollout(checked, env, seed))
    return rows, sum(row["steps"] for row in rows), checked.max_error


def evaluation(args, model, path, reward, *, stage=None):
    with closing(make_env(args.control, args.calibration, reward=reward, training_stage=stage)) as validation:
        restored = SAC.load(path, device="cpu")
        obs, _ = validation.reset(seed=args.eval_seeds[0])
        original, _ = model.predict(obs, deterministic=True)
        loaded, _ = restored.predict(obs, deterministic=True)
        np.testing.assert_allclose(original, loaded, rtol=0., atol=1e-7)
        rows, checked_steps, adapter_error = evaluate_adapter(restored, validation, path, args.eval_seeds)
    filename = "evaluation.json" if stage is None else "stage_evaluation.json"
    summary = summarize(rows)
    report = dict(policy=str(path), reward=reward, start_conditions="official" if stage is None else STAGES[stage][0],
                  summary=summary, episodes=rows)
    if stage is not None:
        target = STAGES[stage][1]
        report.update(stage=stage, target=target, target_episodes=summary[target])
    write_json(args.run_dir / filename, report)
    return dict(save_load_action_max_abs_error=float(np.max(np.abs(original - loaded))),
                adapter_max_abs_error=adapter_error, adapter_verified_actions=checked_steps)


def checkpoint_updates(steps, spec):
    training = spec["training"]
    batch = spec["n_envs"] * training["train_freq"]
    return max(0, steps - training["learning_starts"]) // batch * training["gradient_steps"]


def replay_transitions(model):
    return model.replay_buffer.size() * model.n_envs


def expected_replay_size(steps, spec):
    n_envs = spec["n_envs"]
    return min(steps, spec["training"]["buffer_size"] // n_envs * n_envs)


def save_checkpoint(run_dir, model, spec, log):
    path = run_dir / "checkpoints" / f"step_{model.num_timesteps:08d}"
    path.mkdir(parents=True, exist_ok=False)
    model.save(path / "model.zip")
    model.save_replay_buffer(path / "replay_buffer.pkl")
    write_json(path / "state.json", dict(format=CHECKPOINT_FORMAT, spec=spec, steps=model.num_timesteps,
                                        updates=model._n_updates, replay_size=replay_transitions(model),
                                        training_experience_this_run=log.evidence()))


def training_spec(args, settings):
    return dict(seed=args.seed, reward=args.reward, reward_version=REWARDS[args.reward][0], training=settings,
                n_envs=args.n_envs, curriculum_stage=args.stage, net_arch=NET,
                control_sha256=file_sha256(args.control), calibration_sha256=file_sha256(args.calibration))


def load_checkpoint(path, env, spec):
    state = json.loads((path / "state.json").read_text(encoding="utf-8"))
    expected = spec
    if state["format"] == LEGACY_FORMAT and spec["n_envs"] == 1 and spec["curriculum_stage"] is None:
        expected = {k: v for k, v in spec.items() if k not in ("n_envs", "curriculum_stage")}
    elif state["format"] != CHECKPOINT_FORMAT:
        raise ValueError("Unsupported checkpoint format for this environment count and curriculum stage")
    if state["spec"] != expected:
        raise ValueError("Checkpoint must use the same reward, seed, worker count, stage, SAC settings and profiles")
    model = SAC.load(path / "model.zip", env=env, device="cpu")
    model.load_replay_buffer(path / "replay_buffer.pkl")
    if (model.num_timesteps != state["steps"] or model._n_updates != state["updates"]
            or model._n_updates != checkpoint_updates(model.num_timesteps, spec)
            or model.replay_buffer.n_envs != spec["n_envs"]
            or replay_transitions(model) != state["replay_size"]
            or state["replay_size"] != expected_replay_size(model.num_timesteps, spec)):
        raise ValueError("Checkpoint model, update counter and replay buffer do not match")
    return model


def initialize_model(args, env, profile, spec):
    if args.resume:
        model = load_checkpoint(args.resume, env, spec)
    elif args.init_policy:
        model = SAC.load(args.init_policy, env=env, device="cpu", seed=args.seed, **spec["training"])
        if any(getattr(model, key, None) for key in ("demo_weight", "actor_delay", "actor_lr")):
            raise ValueError("--init-policy requires a pure SAC archive")
        model.num_timesteps = model._n_updates = model._episode_num = 0
    else:
        model = SAC("MlpPolicy", env, device="cpu", seed=args.seed, verbose=0,
                    policy_kwargs={"net_arch": NET}, **spec["training"])
        model.sensor36_contract = CONTRACT
        model.sensor36_profile = profile
    if (getattr(model, "sensor36_contract", None) != CONTRACT
            or json.dumps(model.sensor36_profile, sort_keys=True) != json.dumps(profile, sort_keys=True)):
        raise ValueError("Policy must use the same Sensor36 feature and control profile")
    model.hardware_validated = False
    return model


def worker_reset_seed(args, start_steps):
    if not args.resume:
        return args.seed
    # Start fresh episodes on resume while retaining saved optimization state and replay.
    value = int(np.random.SeedSequence([args.seed, start_steps]).generate_state(1)[0])
    span = SEED_LIMIT - DEVELOPMENT_SEED - args.n_envs + 1
    offset = value % span
    while any(DEVELOPMENT_SEED + offset <= s < DEVELOPMENT_SEED + offset + args.n_envs for s in args.eval_seeds):
        offset = (offset + args.n_envs) % span
    return DEVELOPMENT_SEED + offset


def train(args, spec, raw):
    with closing(make_training_env(args)) as env:
        model = initialize_model(args, env, asdict(Profile.from_env(raw)), spec)
        start_steps = model.num_timesteps
        if start_steps >= args.steps:
            raise ValueError("The total --steps budget must exceed the checkpoint step")
        reset_seed = worker_reset_seed(args, start_steps)
        worker_seeds = list(range(reset_seed, reset_seed + args.n_envs))
        model.set_random_seed(reset_seed)
        model.set_logger(configure(str(args.run_dir / "sb3_log"), ["csv"]))
        initialization = "fresh SB3 defaults"
        if args.resume:
            initialization = "checkpoint"
        elif args.init_policy:
            initialization = "previous pure SAC policy"
        run = dict(
            **spec, command=sys.orig_argv, eval_seeds=args.eval_seeds, requested_steps=args.steps,
            algorithm="stable_baselines3.SAC", initialization=initialization,
            resume=str(args.resume) if args.resume else None,
            init_policy=str(args.init_policy) if args.init_policy else None,
            init_policy_sha256=file_sha256(args.init_policy) if args.init_policy else None,
            start_steps=start_steps, reset_seed=reset_seed, worker_seeds=worker_seeds,
            checkpoint_every=args.checkpoint_every, control_period_s=raw.control_period_s,
            physics_step_s=float(raw.model.opt.timestep), timeout_s=raw.max_physics_time_s,
            driver_speed_limits_rad_s=CAPS.tolist(),
        )
        log = Sensor36TrainingLog(args.run_dir, args.reward, worker_seeds, run)

        initial_actor = [p.detach().clone() for p in model.actor.parameters()]
        initial_critic = [p.detach().clone() for p in model.critic.parameters()]
        initial_replay_size = replay_transitions(model)
        initial_updates = model._n_updates
        start = monotonic()
        while model.num_timesteps < args.steps:
            next_checkpoint = (model.num_timesteps // args.checkpoint_every + 1) * args.checkpoint_every
            duration = min(next_checkpoint, args.steps) - model.num_timesteps
            model.learn(total_timesteps=duration, reset_num_timesteps=False, callback=log)
            model.logger.record("time/total_timesteps", model.num_timesteps)
            model.logger.record("train/n_updates", model._n_updates)
            for key, value in log.evidence().items():
                model.logger.record(f"experience/{key}", value)
            model.logger.dump(step=model.num_timesteps)
            save_checkpoint(args.run_dir, model, spec, log)
        training_seconds = monotonic() - start

        replay = model.replay_buffer
        rows = replay.size()
        size = replay_transitions(model)
        actor_change = max_parameter_change(model.actor, initial_actor)
        critic_change = max_parameter_change(model.critic, initial_critic)
        if (model.num_timesteps != args.steps or model._n_updates != checkpoint_updates(args.steps, spec)
                or size != expected_replay_size(args.steps, spec)
                or initial_replay_size != expected_replay_size(start_steps, spec)
                or not (0. < actor_change < np.inf and 0. < critic_change < np.inf)):
            raise RuntimeError("Unexpected transition, replay, or optimization counters")
        if (replay.observations[:rows].shape != (rows, args.n_envs, 36)
                or replay.actions[:rows].shape != (rows, args.n_envs, 6)
                or not np.isfinite(replay.observations[:rows]).all() or not np.isfinite(replay.rewards[:rows]).all()
                or not np.all(np.abs(replay.actions[:rows]) <= 1.)):
            raise RuntimeError("Unexpected replay transition shape, values or action bounds")

        policy_path = args.run_dir / "policy_final.zip"
        model.save(policy_path)
        bundle = export_bundle(policy_path, args.control, args.run_dir / "bundle", raw)
    validation = evaluation(args, model, bundle / "policy.zip", "basic")
    if args.stage in (1, 2, 3, 4):
        validation["stage_adapter"] = evaluation(args, model, bundle / "policy.zip", args.reward, stage=args.stage)
    metrics = dict(steps_completed=model.num_timesteps, steps_this_run=model.num_timesteps - start_steps,
                   replay_size_initial=initial_replay_size, replay_size_final=size, gradient_updates=model._n_updates,
                   gradient_updates_this_run=model._n_updates - initial_updates,
                   actor_max_parameter_change=actor_change, critic_max_parameter_change=critic_change,
                   reward_sum_max_abs_error=log.max_reward_error, training_seconds=training_seconds,
                   training_experience_this_run=log.evidence(), workers=log.workers, **validation)
    write_json(args.run_dir / "metrics.json", metrics)
    print(metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--reward", choices=tuple(REWARDS), help="defaults to improved_v2 with --stage, otherwise basic")
    parser.add_argument("--stage", choices=tuple(STAGES), type=int, help="training start curriculum stage (1–5)")
    parser.add_argument("--n-envs", type=int, default=1, help="parallel MuJoCo processes; one runs in-process")
    parser.add_argument("--steps", type=int, help="total transitions in the stage, including any resumed checkpoint")
    parser.add_argument("--seed", type=int, help="base training seed; each worker adds its rank")
    parser.add_argument("--eval-seeds", nargs="+", type=int, required=True)
    parser.add_argument("--checkpoint-every", type=int, help="save model and replay every N transitions")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--resume", type=Path, help="checkpoint directory for the same stage, reward and worker count")
    modes.add_argument("--init-policy", type=Path, help="previous pure SAC ZIP to train on fresh replay")
    modes.add_argument("--evaluate", type=Path, help="evaluate a saved Sensor36 ZIP from official starts without training")
    args = parser.parse_args()
    args.reward = args.reward or ("improved_v2" if args.stage is not None else "basic")
    if min(args.eval_seeds) < DEVELOPMENT_SEED or len(set(args.eval_seeds)) != len(args.eval_seeds):
        parser.error(f"Use unique development evaluation seeds >= {DEVELOPMENT_SEED}")
    torch.set_num_threads(1)
    if args.evaluate:
        model = SAC.load(args.evaluate, device="cpu")
        args.run_dir.mkdir(parents=True, exist_ok=False)
        write_json(args.run_dir / "metrics.json", evaluation(args, model, args.evaluate, args.reward))
        return

    if not 1 <= args.n_envs <= TRAINING["buffer_size"]:
        parser.error("--n-envs must be positive and fit in the replay buffer")
    settings, batch = parallel_settings(args.n_envs)
    if args.steps is None:
        args.steps = ceil_to_batch(5000, batch)
    if args.checkpoint_every is None:
        args.checkpoint_every = ceil_to_batch(10000, batch)
    if args.steps <= settings["learning_starts"] or args.steps % batch:
        parser.error(f"--steps must exceed the warmup ({settings['learning_starts']}) and be a multiple of {batch}")
    if args.checkpoint_every <= 0 or args.checkpoint_every % batch:
        parser.error(f"--checkpoint-every must be a positive multiple of {batch}")
    if (args.seed is None or not DEVELOPMENT_SEED <= args.seed <= SEED_LIMIT - args.n_envs
            or any(args.seed <= s < args.seed + args.n_envs for s in args.eval_seeds)):
        parser.error(f"Use distinct worker and evaluation seeds, with base training seed >= {DEVELOPMENT_SEED}")

    spec = training_spec(args, settings)
    with closing(make_env(args.control, args.calibration, reward="basic")) as raw:
        if (raw.control_period_s != .04 or raw.max_physics_time_s != 30.
                or raw.observation_space.shape != (36,) or raw.action_space.shape != (6,)):
            raise ValueError("Expected the 40 ms, 30 s Sensor36 pick-and-place environment")
        args.run_dir.mkdir(parents=True, exist_ok=False)
        train(args, spec, raw)


if __name__ == "__main__":
    main()
