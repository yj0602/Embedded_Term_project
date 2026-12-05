"""Curriculum, imitation and restrained online SAC for a MuJoCo expert."""

import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
import torch
from torch import nn

from .expert_env import ExpertPickPlaceEnv
from .expert_robust import (
    BoundedExplorationPolicy, ExpertFeatures, MILESTONES, PlacementFeatures, ReleaseAwareExpertEnv,
    actor_mean, clone_loss, evaluate,
)
from .pipeline import control_digest, write_json
from .train_expert import CENTER, EXPERT_CONTRACT, NEAR, load_expert


RADII = ([.009, .012, .24], [.019, .034, .47], [.030, .060, np.pi])
HOME = [(24800, CENTER), (24803, NEAR[3]), (24805, NEAR[5])]
DEVELOPMENT = [(24900 + i, None) for i in range(10)]
HOLDOUT = [(25300 + i, None) for i in range(10)]
FRESH_HOLDOUT = [(26700 + i, None) for i in range(10)]


def stage_cases(stage):
    rng = np.random.default_rng(26500 + stage)
    spawns = np.asarray(CENTER) + rng.uniform(-1, 1, size=(4, 3)) * RADII[stage]
    return [*HOME, *[(26500 + 10 * stage + i, spawn) for i, spawn in enumerate(spawns)]]


def key_for(path):
    rows = json.loads(path.read_text(encoding="utf-8"))["episodes"]
    center = int(rows[0]["is_success"])
    anchors = sum(r["is_success"] for r in rows[:len(HOME)])
    scores = tuple(sum(r.get(k, False) for r in rows) for k in reversed(MILESTONES))
    # Rank by actual success and stage, while preserving the central success.
    return (center, int(anchors >= 2), *scores), anchors, scores[0] - anchors


class DemoBatches:
    def __init__(self, paths, seed, late_bias=1.):
        self.rng = np.random.default_rng(seed)
        obs, actions, tiers, phases = [], [], [], []
        for archive in paths:
            with np.load(archive) as data:
                obs.append(data["obs"])
                actions.append(data["action"])
                tiers.append(np.minimum(data["tier"], 2) if "tier" in data else np.full(len(obs[-1]), -1))
                phases.append(data["phase"] if "phase" in data else np.full(len(obs[-1]), -1))
        self.obs = torch.from_numpy(np.concatenate(obs).astype(np.float32))
        self.actions = torch.from_numpy(np.concatenate(actions).astype(np.float32))
        self.tiers = np.concatenate(tiers)
        self.phases = np.concatenate(phases)
        self.late_bias = late_bias
        self.set_stage(0)

    def set_stage(self, stage):
        self.groups = []
        for tier in range(-1, stage + 1):
            indices = np.flatnonzero(self.tiers == tier)
            if not len(indices):
                continue
            # Sample each newly admitted tier as well as the central archives.
            _, inverse, counts = np.unique(self.phases[indices], return_inverse=True, return_counts=True)
            weights = 1 / np.sqrt(counts[inverse])
            weights[np.isin(self.phases[indices], [5, 6, 7])] *= self.late_bias
            self.groups.append((indices, weights / weights.sum()))

    def draw(self, size):
        counts = self.rng.multinomial(size, np.ones(len(self.groups)) / len(self.groups))
        indices = np.concatenate([self.rng.choice(group, n, p=weights)
                                  for n, (group, weights) in zip(counts, self.groups)])
        return self.obs[indices], self.actions[indices]


class AnchoredSAC(SAC):
    def _excluded_save_params(self):
        return [*super()._excluded_save_params(), "examples", "anchor"]

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        return super()._sample_action(0, action_noise, n_envs)

    def _update_learning_rate(self, optimizers):
        super()._update_learning_rate(optimizers)
        for group in self.actor.optimizer.param_groups:
            group["lr"] = self.actor_lr

    def train(self, gradient_steps, batch_size=64):
        def add_regularization(optimizer, args, kwargs):
            x, y = self.examples.draw(batch_size)
            replay_obs = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env).observations
            with torch.enable_grad():
                mean = actor_mean(self.actor, replay_obs)
                with torch.no_grad():
                    prior = actor_mean(self.anchor, replay_obs)
                anchor_loss = nn.functional.smooth_l1_loss(mean.tanh(), prior.tanh(), beta=.12)
                loss = self.clone_weight * clone_loss(self.actor, x, y) + self.anchor_weight * anchor_loss
                loss.backward()

        handle = self.actor.optimizer.register_step_pre_hook(add_regularization)
        try:
            super().train(gradient_steps, batch_size)
        finally:
            handle.remove()


def load_actor_with_features(target, source):
    state = source.state_dict()
    key = "latent_pi.0.weight"
    difference = target.state_dict()[key].shape[1] - state[key].shape[1]
    if difference > 0:
        state[key] = nn.functional.pad(state[key], (0, difference))
    target.load_state_dict(state)


def offline(args, env, examples, model, cfg):
    best_path = args.start
    updates = 0
    attained = args.offline_start_stage - 1
    lr = args.offline_lr if args.offline_lr is not None else (.00032 if args.start else .00075)
    optimizer = torch.optim.Adam(model.actor.parameters(), lr=lr)
    history = []
    if args.start:
        load_actor_with_features(model.actor, load_expert(args.start, cfg["control_sha256"]).actor)
    for stage in range(args.offline_start_stage, 3):
        examples.set_stage(stage)
        previous_path = best_path
        best_rank = None
        progressed = False
        cases = stage_cases(stage)
        for attempt in range(args.blocks):
            model.policy.set_training_mode(True)
            for _ in range(args.block_updates):
                obs, target = examples.draw(256)
                # Small sensor-scale perturbations in the continuous relative inputs
                # make the actor learn a neighbourhood around each physical rollout.
                perturbed = obs.clone()
                perturbed[:, :34] += torch.randn_like(perturbed[:, :34]) * .0015
                loss = clone_loss(model.actor, perturbed, target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            updates += args.block_updates
            label = f"stage_{stage}_updates_{updates}"
            path = args.run_dir / f"{label}.json"
            evaluate(model, env, cases, path)
            rank, anchors, exploration = key_for(path)
            checkpoint = args.run_dir / f"policy_{label}.zip"
            model.save(checkpoint)
            history.append(dict(stage=stage, updates=updates, validation=path.name, anchor_successes=anchors,
                                expanded_successes=exploration, central=bool(rank[0]),
                                last_loss=float(loss.detach())))
            if best_rank is None or rank > best_rank:
                best_path, best_rank = checkpoint, rank
            if rank[0] and anchors >= 2 and exploration >= 2:
                attained = stage
                progressed = True
                break
        if not progressed:
            if previous_path is not None and not (best_rank[0] and best_rank[1]):
                best_path = previous_path
            break
        model.actor.load_state_dict(load_expert(best_path, cfg["control_sha256"]).actor.state_dict())
    source = load_expert(best_path, cfg["control_sha256"])
    load_actor_with_features(model.actor, source.actor)
    with torch.no_grad():
        model.actor.log_std.weight.zero_()
        model.actor.log_std.bias.fill_(np.log(args.std))
    model.save(args.run_dir / "policy_selected.zip")
    write_json(args.run_dir / "curriculum.json", {"levels_passed": attained + 1, "updates": updates,
               "selected_source": str(best_path), "history": history})
    return model, {"offline_updates": updates, "levels_passed": attained + 1}


def online(args, env, monitor, examples, model, cfg):
    control = cfg["control_sha256"]
    previous = load_expert(args.start, control)
    model.actor.load_state_dict(previous.actor.state_dict())
    model.anchor, model.examples = previous.actor, examples
    model.actor_lr, model.clone_weight, model.anchor_weight = args.actor_lr, args.bc_weight, args.anchor_weight
    with torch.no_grad():
        model.actor.log_std.weight.zero_()
        model.actor.log_std.bias.fill_(np.log(args.std))
    cases = HOME + DEVELOPMENT
    path = args.run_dir / "online_0.json"
    evaluate(previous, env, cases, path)
    initial, _, _ = key_for(path)
    best_score, best_path = initial, args.start
    declines = observations = 0
    stage = args.train_stage
    stop = "budget_complete"
    while model.num_timesteps < args.steps:
        examples.set_stage(stage)
        monitor.unwrapped.spawn_radius = np.array(RADII[stage])
        budget = min(args.interval, args.steps - model.num_timesteps)
        model.learn(total_timesteps=budget, reset_num_timesteps=False)
        observations = model.num_timesteps
        candidate = args.run_dir / f"policy_{observations}.zip"
        model.save(candidate)
        path = args.run_dir / f"online_{observations}.json"
        evaluate(model, env, cases, path)
        score, anchors, wide = key_for(path)
        if score > best_score:
            best_score, best_path = score, candidate
        declines = declines + 1 if score[:3] < initial[:3] else 0
        if declines >= 2:
            stop = "development_regression"
            break
        if stage < 2 and score[0] and anchors >= 2 and wide >= 6:
            stage += 1
    model.save_replay_buffer(args.run_dir / "replay_online.pkl")
    winner = load_expert(best_path, control)
    winner.save(args.run_dir / "policy_selected.zip")
    return winner, {"online_transitions": observations, "stop": stop, "selected_source": str(best_path),
                    "last_training_stage": stage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("offline", "online", "evaluate"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--data", type=Path, nargs="*", default=[])
    parser.add_argument("--start", type=Path)
    parser.add_argument("--block-updates", type=int, default=2700)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--offline-start-stage", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--late-bias", type=float, default=1.)
    parser.add_argument("--offline-lr", type=float)
    parser.add_argument("--placement-features", action="store_true")
    parser.add_argument("--seed", type=int, default=26600)
    parser.add_argument("--steps", type=int, default=36000)
    parser.add_argument("--interval", type=int, default=9000)
    parser.add_argument("--std", type=float, default=.014)
    parser.add_argument("--actor-lr", type=float, default=1.2e-5)
    parser.add_argument("--bc-weight", type=float, default=10.)
    parser.add_argument("--anchor-weight", type=float, default=8.)
    parser.add_argument("--bounded-std", action="store_true")
    parser.add_argument("--release-hold-shaping", action="store_true")
    parser.add_argument("--warmup-steps", type=int, default=4000)
    parser.add_argument("--train-stage", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--fresh-holdout", action="store_true")
    args = parser.parse_args()
    if args.mode != "offline" and args.start is None:
        parser.error("this mode requires a source policy")
    if args.seed < 22000 or min(args.block_updates, args.blocks, args.interval, args.steps, args.warmup_steps) <= 0:
        parser.error("use a development seed and positive budgets")
    if args.late_bias <= 0 or (args.offline_lr is not None and args.offline_lr <= 0):
        parser.error("late phase weight and offline learning rate must be positive")
    if args.mode != "evaluate" and not args.data:
        parser.error("training requires demonstration data")
    if (args.offline_start_stage or args.placement_features) and (args.mode != "offline" or not args.start):
        parser.error("curriculum continuation requires an offline source policy")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    control = args.run_dir / "policy_control.yaml"
    control.write_bytes(args.control.read_bytes())
    cal = json.loads(args.calibration.read_text(encoding="utf-8"))
    cal["transport_shaping"] = True
    cfg = {**{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
              if key != "data"}, "data": [str(p) for p in args.data], "control_sha256": control_digest(control),
           "reward": "calibrated transport with release cost" if args.release_hold_shaping
           else "existing calibrated transport", "gamma": .995, "critic_lr": .00010,
           "ent_coef": .007, "batch_size": 192, "train_freq": 4, "gradient_steps": 2}
    write_json(args.run_dir / "settings.json", cfg)
    environment = ReleaseAwareExpertEnv if args.release_hold_shaping else ExpertPickPlaceEnv
    with closing(environment(policy_config_path=control, calibration=cal)) as env:
        if args.mode == "evaluate":
            model = load_expert(args.start, cfg["control_sha256"])
            metrics = {"source": str(args.start)}
        else:
            raw = environment(policy_config_path=control, calibration=cal, spawn_radius=np.array(RADII[0]))
            with closing(Monitor(raw, filename=str(args.run_dir / "training.monitor.csv"),
                                 info_keywords=("aligned", "steady_grasp", "lifted", "carried", "released",
                                                "is_success", "end_reason"))) as monitor:
                examples = DemoBatches(args.data, args.seed, args.late_bias)
                if args.start:
                    prev = load_expert(args.start, cfg["control_sha256"])
                    policy_kwargs = prev.policy_kwargs.copy()
                    if args.placement_features:
                        policy_kwargs["features_extractor_class"] = PlacementFeatures
                else:
                    policy_kwargs = {"net_arch": [192, 192], "activation_fn": nn.SiLU,
                                     "features_extractor_class": ExpertFeatures}
                policy_class = BoundedExplorationPolicy if args.bounded_std else "MlpPolicy"
                model = AnchoredSAC(policy_class, monitor, device="cpu", seed=args.seed,
                                    buffer_size=80000, learning_starts=args.warmup_steps, gamma=cfg["gamma"],
                                    ent_coef=cfg["ent_coef"], learning_rate=cfg["critic_lr"],
                                    batch_size=cfg["batch_size"], train_freq=cfg["train_freq"],
                                    gradient_steps=cfg["gradient_steps"],
                                    replay_buffer_kwargs={"handle_timeout_termination": False},
                                    policy_kwargs=policy_kwargs)
                model.expert_observation_contract = EXPERT_CONTRACT
                model.expert_control_sha256 = cfg["control_sha256"]
                if args.mode == "offline":
                    model, metrics = offline(args, env, examples, model, cfg)
                else:
                    model, metrics = online(args, env, monitor, examples, model, cfg)
        for label, cases in (("central", HOME), ("development", DEVELOPMENT), ("holdout", HOLDOUT)):
            evaluate(model, env, cases, args.run_dir / f"{label}.json", traces=True)
        if args.fresh_holdout:
            evaluate(model, env, FRESH_HOLDOUT, args.run_dir / "fresh_holdout.json", traces=True)
    write_json(args.run_dir / "metrics.json", metrics)


if __name__ == "__main__":
    main()
