"""Targeted imitation and critic warm-start experiments for the 44D expert."""

import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np
from stable_baselines3.common.monitor import Monitor
import torch
from torch.nn import functional as F

from .expert_env import ExpertPickPlaceEnv
from .expert_robust import BoundedExplorationPolicy, actor_mean, clone_loss, evaluate
from .pipeline import control_digest, write_json
from .train_expert import EXPERT_CONTRACT, load_expert
from .train_robust_expert import AnchoredSAC, DEVELOPMENT, DemoBatches, HOME


class TargetBatches:
    """Sample physical failure phases separately from successful policy anchors."""

    def __init__(self, folder, seed, focus):
        self.rng = np.random.default_rng(seed)
        obs, actions, groups, phases = [], [], [], []
        pattern = "carry_?.npz" if focus == "carry" else "targeted_?.npz"
        for path in sorted(folder.glob(pattern)):
            with np.load(path) as data:
                obs.append(data["obs"])
                actions.append(data["action"])
                groups.append(data["group"])
                phases.append(data["phase"])
        obs = np.concatenate(obs)
        actions = np.concatenate(actions)
        group = np.concatenate(groups)
        phase = np.concatenate(phases)
        grasp = (group == "grasp") & np.isin(phase, [1, 2, 3])
        placement = (group == "placement") & np.isin(phase, [5, 6, 7, 8])
        masks = [placement] if focus == "carry" else [grasp]
        if focus == "mixed":
            masks.append(placement)
        self.examples = [(torch.from_numpy(obs[m]), torch.from_numpy(actions[m])) for m in masks]
        if not all(len(x) for x, _ in self.examples):
            raise ValueError("No demonstrations in a required failure group")
        support, anchor = [], []
        for path in sorted(folder.glob("anchor_?.npz")):
            with np.load(path) as data:
                support.append(data["obs"])
                anchor.append(data["action"])
        self.support = torch.from_numpy(np.concatenate(support))
        self.anchor = torch.from_numpy(np.concatenate(anchor))

    def target(self, count=128):
        draws = []
        for x, y in self.examples:
            indices = self.rng.integers(len(x), size=count // len(self.examples))
            draws.append((x[indices], y[indices]))
        return tuple(torch.cat(fragments) for fragments in zip(*draws))

    def successful(self, count=192):
        ids = self.rng.integers(len(self.support), size=count)
        return self.support[ids], self.anchor[ids]


def benchmark(model, env, cases, out):
    evaluate(model, env, cases, out)
    return benchmark_report(out)


def benchmark_report(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    counts = data["counts"]
    rows = data["episodes"]
    home = sum(r["is_success"] for r in rows[:3])
    development = sum(r["is_success"] for r in rows[3:13])
    difficult = counts["is_success"] - home - development
    return {"central": home, "development": development, "difficult": difficult,
            "stages": counts}


def imitation(args, actor_model, env, broad, cases, initial_report):
    targeted = TargetBatches(args.target_dir, args.seed, args.focus)
    optimizer = torch.optim.Adam(actor_model.actor.parameters(), lr=args.lr)
    best_score = (initial_report["development"], initial_report["difficult"])
    best = args.start
    history = []
    for block in range(1, args.blocks+1):
        actor_model.policy.set_training_mode(True)
        for _ in range(args.updates):
            x, y = targeted.target()
            wide_x, wide_y = broad.draw(64)
            support, preserved = targeted.successful()
            mean = actor_mean(actor_model.actor, support).tanh()
            # Preserve full outputs on states visited in successful source rollouts.
            preserve = F.smooth_l1_loss(mean, preserved, beta=.04)
            loss = clone_loss(actor_model.actor, x, y) + .18 * clone_loss(actor_model.actor, wide_x, wide_y)
            loss = loss + 9. * preserve
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        step = block * args.updates
        artifact = args.run_dir / f"policy_bc_{step}.zip"
        actor_model.save(artifact)
        score = benchmark(actor_model, env, cases, args.run_dir / f"bc_{step}.json")
        score.update(updates=step, preservation_loss=float(preserve.detach()), checkpoint=str(artifact))
        history.append(score)
        rank = (score["development"], score["difficult"])
        if score["central"] == 3 and score["development"] >= 8 and rank > best_score:
            best, best_score = artifact, rank
    return best, dict(mode="imitation", focus=args.focus, updates=args.updates*args.blocks,
                      transitions=0, history=history, selected=str(best))


def pretrain_online_critic(model, steps):
    """Warm only the critic using the actor's own, already collected replay."""
    losses = []
    temperature = (model.ent_coef_tensor if model.ent_coef_optimizer is None
                   else model.log_ent_coef.detach().exp())
    model.policy.set_training_mode(True)
    for update in range(steps):
        data = model.replay_buffer.sample(model.batch_size, env=model.get_vec_normalize_env())
        with torch.no_grad():
            next_act, next_log = model.actor.action_log_prob(data.next_observations)
            q = torch.minimum(*model.critic_target(data.next_observations, next_act))
            target = data.rewards + (1 - data.dones)*model.gamma*(q - temperature*next_log.reshape(-1, 1))
        values = model.critic(data.observations, data.actions)
        loss = .5 * sum(F.mse_loss(value, target) for value in values)
        model.critic.optimizer.zero_grad()
        loss.backward()
        model.critic.optimizer.step()
        losses.append(float(loss.detach()))
        if update % model.target_update_interval == 0:
            with torch.no_grad():
                for source, dest in zip(model.critic.parameters(), model.critic_target.parameters(), strict=True):
                    dest.lerp_(source, model.tau)
    return losses


def online(args, actor_model, env, broad, cases, initial_report, calibration, control):
    raw = ExpertPickPlaceEnv(policy_config_path=control, calibration=calibration)
    with closing(Monitor(raw, filename=str(args.run_dir / "training.monitor.csv"),
                         info_keywords=("is_success", "end_reason"))) as monitor:
        model = AnchoredSAC(BoundedExplorationPolicy, monitor, device="cpu", seed=args.seed,
                            buffer_size=30000, learning_starts=args.warmup, gamma=.995,
                            ent_coef=.007, learning_rate=.00010, batch_size=192,
                            train_freq=4, gradient_steps=1,
                            replay_buffer_kwargs={"handle_timeout_termination": False},
                            policy_kwargs=actor_model.policy_kwargs.copy())
        model.expert_observation_contract = EXPERT_CONTRACT
        model.expert_control_sha256 = control_digest(control)
        model.actor.load_state_dict(actor_model.actor.state_dict())
        model.anchor, model.examples = actor_model.actor, broad
        model.actor_lr, model.clone_weight, model.anchor_weight = args.actor_lr, 10., 8.
        with torch.no_grad():
            model.actor.log_std.weight.zero_()
            model.actor.log_std.bias.fill_(float(np.log(.009)))
        model.learn(total_timesteps=args.warmup)
        # The warm-start changes critic parameters. Keep the rollout and
        # subsequent replay sampling random streams matched to the control.
        numpy_state, torch_state = np.random.get_state(), torch.random.get_rng_state()
        losses = pretrain_online_critic(model, args.critic_updates)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        print("critic-only updates", len(losses), "actor SAC updates", model._n_updates, flush=True)
        best = args.start
        best_rank = initial_report["development"], initial_report["difficult"]
        history = []
        budget = args.steps - args.warmup
        interval = args.checkpoint_every or budget
        for spent in range(0, budget, interval):
            model.learn(total_timesteps=min(interval, budget - spent), reset_num_timesteps=False)
            step = model.num_timesteps
            path = args.run_dir / f"policy_sac_{step}.zip"
            model.save(path)
            name = "after_sac.json" if step == args.steps else f"at_sac_{step}.json"
            result = benchmark(model, env, cases, args.run_dir / name)
            history.append(dict(result, transitions=step, sac_gradient_updates=model._n_updates))
            rank = result["development"], result["difficult"]
            if result["central"] == 3 and result["development"] >= 8 and rank > best_rank:
                best, best_rank = path, rank
        model.save_replay_buffer(args.run_dir / "replay_online.pkl")
        return best, dict(mode="online", transitions=int(model.num_timesteps), updates=0,
                          critic_only_updates=len(losses), critic_loss_first=float(np.mean(losses[:25])) if losses else None,
                          critic_loss_last=float(np.mean(losses[-25:])) if losses else None,
                          sac_gradient_updates=model._n_updates, history=history, selected=str(best))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("imitation", "online"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--baseline-hard", type=Path, required=True)
    parser.add_argument("--baseline-score", type=Path)
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--focus", choices=("grasp", "mixed", "carry"), default="mixed")
    parser.add_argument("--seed", type=int, default=27700)
    parser.add_argument("--lr", type=float, default=.000065)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--updates", type=int, default=600)
    parser.add_argument("--steps", type=int, default=6400)
    parser.add_argument("--warmup", type=int, default=3200)
    parser.add_argument("--actor-lr", type=float, default=2.e-6)
    parser.add_argument("--critic-updates", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="Evaluate and save after this many online transitions past warmup")
    args = parser.parse_args()
    if args.seed < 22000 or min(args.blocks, args.updates, args.warmup) <= 0:
        parser.error("Use development seeds and positive budgets")
    if args.mode == "online" and (args.steps <= args.warmup or args.steps % 4 or args.warmup % 4):
        parser.error("Online budget and warmup must use complete batches")
    if args.checkpoint_every < 0 or args.checkpoint_every % 4:
        parser.error("Checkpoint intervals must be nonnegative multiples of the training frequency")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    profile = args.run_dir / "policy_control.yaml"
    profile.write_bytes(args.control.read_bytes())
    cal = json.loads(args.calibration.read_text(encoding="utf-8"))
    cal["transport_shaping"] = True
    dataset = DemoBatches(args.data, args.seed)
    dataset.set_stage(2)
    actor_model = load_expert(args.start, control_digest(profile))
    hard = json.loads(args.baseline_hard.read_text(encoding="utf-8"))["episodes"]
    cases = HOME + DEVELOPMENT + [(row["seed"], row["spawn"]) for row in hard]
    saved = {k: ([str(p) for p in v] if k == "data" else str(v) if isinstance(v, Path) else v)
             for k, v in vars(args).items()}
    write_json(args.run_dir / "settings.json", saved)
    with closing(ExpertPickPlaceEnv(policy_config_path=profile, calibration=cal)) as env:
        if args.baseline_score is not None:
            prior_scores = json.loads(args.baseline_score.read_text(encoding="utf-8"))["episodes"]
            if [row["seed"] for row in prior_scores] != [seed for seed, _ in cases]:
                raise ValueError("The reused baseline does not cover the identical development cases")
            baseline = benchmark_report(args.baseline_score)
        else:
            baseline = benchmark(actor_model, env, cases, args.run_dir / "baseline.json")
        if args.mode == "imitation":
            _, report = imitation(args, actor_model, env, dataset, cases, baseline)
        else:
            _, report = online(args, actor_model, env, dataset, cases, baseline, cal, profile)
    write_json(args.run_dir / "metrics.json", dict(baseline=baseline, **report))


if __name__ == "__main__":
    main()
