"""Train or evaluate a simulation-only SAC expert for the full task."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
import torch

from .expert_env import expert_factory
from .pipeline import control_digest, write_json


STAGES = ("aligned", "steady_grasp", "lifted", "carried", "placed", "released", "is_success")
EXPERT_CONTRACT = "privileged-simulation-44-v1"
CENTER = (.300, 0., 0.)
NEAR = (CENTER, (.297, .003, 0.), (.303, -.003, 0.),
        (.2986, -.0007, .018), (.3009, .0017, -.026), (.2994, -.0021, -.018))


def evaluate(model, env, cases, out, label, traces=False):
    rows = []
    for seed, spawn in cases:
        obs, info = env.reset(seed=seed, options={"diagnostic_spawn": spawn})
        assert not info["cube_other_contacts"]
        initial_spawn = info["initial_spawn"]
        commands = []
        max_contact = max_clearance = 0.0
        path = []
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            out_xyz = info["tcp_xyz_m"]
            p = info["placement"]
            commands.append(bool(info["commands_rejected"]))
            max_contact = max(max_contact, info["longest_bilateral_contact_s"])
            max_clearance = max(max_clearance, p["cube_lowest_m"] - env.surface_z_m)
            if traces:
                path.append([info["physics_time_s"], *out_xyz, *p["cube_center_m"], *action,
                             info["robot_qpos_rad"][-1], info["longest_bilateral_contact_s"],
                             int(bool(info["interference"])), int(commands[-1]), info["close_readiness"],
                             *[int(info[k]) for k in STAGES]])
            if terminated or truncated:
                break
        if traces:
            header = ["time_s", "tcp_x", "tcp_y", "tcp_z", "cube_x", "cube_y", "cube_z",
                      *["action_" + str(i) for i in range(6)], "opening_rad", "bilateral_s",
                      "interference", "ik_rejected", "readiness", *STAGES]
            with (out / f"{label}_{seed}_trace.csv").open("x", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(header)
                writer.writerows(path)
        rows.append(dict(seed=seed, spawn=initial_spawn,
                         **{k: bool(info[k]) for k in STAGES},
                         official_grasp=bool(info["grasped"]), time_s=info["physics_time_s"],
                         end_reason=info["end_reason"], max_bilateral_s=max_contact,
                         max_clearance_m=max_clearance, longest_hold_s=env.tracker.longest_hold_s,
                         rejected_fraction=float(np.mean(commands)),
                         final_goal_error_m=float(np.linalg.norm(
                             info["placement"]["cube_center_m"][:2] - env.target_center_xy_m))))
    counts = {key: sum(row[key] for row in rows) for key in STAGES}
    write_json(out / f"{label}.json", dict(episodes=rows, counts=counts))
    key = (*[counts[s] for s in reversed(STAGES)], -sum(r["final_goal_error_m"] for r in rows))
    print(label, key[:len(STAGES)], [(r["seed"], r["end_reason"], round(r["time_s"], 2))
                                      for r in rows], flush=True)
    return key


def supervision(actor, obs, actions):
    latent = actor.latent_pi(actor.extract_features(obs, actor.features_extractor))
    raw = actor.mu(latent)
    # Fit normalized control commands before squashing so release targets at +1
    # retain gradients during imitation. The position, wrist and grip channels
    # are still predicted by the same SAC actor.
    targets = torch.atanh(actions.clamp(-.99, .998))
    delta = torch.nn.functional.smooth_l1_loss(raw, targets, reduction="none", beta=.2)
    return (delta * raw.new_tensor([2., 2., 3., .7, 1., 1.])).mean()


def load_expert(path, control_hash):
    model = SAC.load(path, device="cpu")
    if getattr(model, "expert_observation_contract", None) != EXPERT_CONTRACT:
        raise ValueError("Expected a simulation expert with a privileged observation contract")
    if getattr(model, "expert_control_sha256", control_hash) != control_hash:
        raise ValueError("The expert checkpoint uses a different control profile")
    return model


class DemonstrationRegularizedSAC(SAC):
    """Online SAC with an auxiliary supervised actor update from a separate dataset."""

    def _excluded_save_params(self):
        return [*super()._excluded_save_params(), "demo_obs", "demo_actions"]

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        # Fill the initial replay window with the pretrained stochastic actor
        # while preserving SB3's delayed critic and actor updates.
        return super()._sample_action(0, action_noise, n_envs)

    def train(self, gradient_steps, batch_size=64):
        def add_imitation_gradient(optimizer, args, kwargs):
            # Apply imitation and SAC gradients in one optimizer step.
            indices = torch.randint(len(self.demo_obs), (batch_size,))
            with torch.enable_grad():
                loss = supervision(self.actor, self.demo_obs[indices], self.demo_actions[indices])
                loss.mul(self.demo_weight).backward()

        hook = self.actor.optimizer.register_step_pre_hook(add_imitation_gradient)
        try:
            super().train(gradient_steps, batch_size)
        finally:
            hook.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--bc-updates", type=int, default=5000)
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--interval", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=24500)
    parser.add_argument("--start-policy", type=Path)
    parser.add_argument("--evaluate-policy", type=Path)
    parser.add_argument("--near-radius", type=float, default=.001)
    parser.add_argument("--train-random", action="store_true")
    parser.add_argument("--validate-random", action="store_true")
    parser.add_argument("--random-first-seed", type=int, default=24900)
    parser.add_argument("--random-episodes", type=int, default=10)
    parser.add_argument("--transport-shaping", action="store_true")
    parser.add_argument("--initial-actor-std", type=float, default=.055)
    parser.add_argument("--bc-validation-interval", type=int, default=500)
    args = parser.parse_args()
    if args.steps < 0 or args.bc_updates < 0 or min(args.interval, args.bc_validation_interval) <= 0:
        parser.error("budgets must be nonnegative and validation intervals must be positive")
    if args.seed < 22000 or args.near_radius < 0 or args.initial_actor_std <= 0:
        parser.error("use a development seed, nonnegative radius and positive actor standard deviation")
    if args.random_first_seed < 22000 or args.random_episodes <= 0:
        parser.error("use development evaluation seeds and at least one random episode")
    torch.set_num_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    calibration = json.loads(args.data.with_suffix(".json").read_text(encoding="utf-8"))
    calibration["transport_shaping"] = args.transport_shaping
    control = args.run_dir / "policy_control.yaml"
    control.write_bytes(args.control.read_bytes())
    control_hash = control_digest(control)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    write_json(args.run_dir / "settings.json", {
        **settings, "observation": EXPERT_CONTRACT, "actions": "standard-6", "control_sha256": control_hash,
        "contact_height_band_m": calibration["contact_height_band_m"],
        "net_arch": [128, 128], "learning_rate": .00006, "gamma": .99, "tau": .005,
        "ent_coef": .01, "batch_size": 256, "train_freq": 4, "gradient_steps": 2,
        "buffer_size": 100000, "learning_starts": 1000, "demo_weight": 6.,
        "handle_timeout_termination": False,
    })
    env = expert_factory(control, calibration)()
    near_cases = [(24800 + i, spawn) for i, spawn in enumerate(NEAR)]
    random_cases = [(args.random_first_seed + i, None) for i in range(args.random_episodes)]
    if args.evaluate_policy:
        model = load_expert(args.evaluate_policy, control_hash)
        evaluate(model, env, near_cases, args.run_dir, "near", traces=True)
        evaluate(model, env, random_cases, args.run_dir, "random", traces=True)
        env.close()
        return
    radius = None if args.train_random else args.near_radius * np.array([1., 1., 4.])
    training_cases = random_cases if args.validate_random else near_cases
    quick_cases = random_cases[:4] if args.validate_random else near_cases[:1] + near_cases[3:]
    train_env = Monitor(expert_factory(control, calibration, radius)(),
                        filename=str(args.run_dir / "training.monitor.csv"),
                        info_keywords=STAGES + ("end_reason",))
    data = np.load(args.data)
    demo_obs = torch.as_tensor(data["obs"], dtype=torch.float32)
    demo_actions = torch.as_tensor(data["action"], dtype=torch.float32)
    assert tuple(demo_obs.shape[1:]) == env.observation_space.shape
    assert tuple(demo_actions.shape[1:]) == env.action_space.shape
    model = DemonstrationRegularizedSAC(
        "MlpPolicy", train_env, device="cpu", seed=args.seed, learning_rate=.00006,
        gamma=.99, tau=.005, ent_coef=.01, buffer_size=100000, use_sde=False,
        batch_size=256, train_freq=4, gradient_steps=2, learning_starts=1000,
        replay_buffer_kwargs={"handle_timeout_termination": False},
        policy_kwargs={"net_arch": [128, 128]}, verbose=0,
    )
    model.demo_obs, model.demo_actions, model.demo_weight = demo_obs, demo_actions, 6.
    model.expert_observation_contract = EXPERT_CONTRACT
    model.expert_control_sha256 = control_hash
    if args.start_policy:
        previous = load_expert(args.start_policy, control_hash)
        model.policy.load_state_dict(previous.policy.state_dict())
    best_bc = None
    if args.bc_updates:
        optimizer = torch.optim.Adam(model.actor.parameters(), lr=.0003 if args.start_policy else .001)
        for update in range(1, args.bc_updates + 1):
            ids = torch.randint(len(demo_obs), (256,))
            loss = supervision(model.actor, demo_obs[ids], demo_actions[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if update % args.bc_validation_interval == 0 or update == args.bc_updates:
                print("supervised updates", update, "batch loss", loss.item(), flush=True)
                score = evaluate(model, env, quick_cases, args.run_dir, f"bc_{update}")
                if best_bc is None or score > best_bc:
                    best_bc = score
                    model.save(args.run_dir / "policy_bc_best")
        model.save(args.run_dir / "policy_bc_last")
        bc_last = evaluate(model, env, training_cases, args.run_dir, "bc_last_validation")
        model.policy.load_state_dict(SAC.load(args.run_dir / "policy_bc_best", device="cpu").policy.state_dict())
        bc_center = evaluate(model, env, training_cases, args.run_dir, "bc_best_validation")
        if bc_last > bc_center:
            model.policy.load_state_dict(SAC.load(args.run_dir / "policy_bc_last", device="cpu").policy.state_dict())
    with torch.no_grad():
        model.actor.log_std.weight.zero_()
        model.actor.log_std.bias.fill_(np.log(args.initial_actor_std))
    model.save(args.run_dir / "policy_before_online")
    baseline = evaluate(model, env, training_cases, args.run_dir, "before_online", traces=True)

    best_online, best_step = None, 0
    stop_reason = "budget_complete"
    declines = 0
    while model.num_timesteps < args.steps:
        steps = min(args.interval, args.steps - model.num_timesteps)
        model.learn(total_timesteps=steps, reset_num_timesteps=False)
        step = model.num_timesteps
        model.save(args.run_dir / f"policy_{step}")
        score = evaluate(model, env, training_cases, args.run_dir, f"online_{step}", traces=True)
        if best_online is None or score > best_online:
            best_online, best_step = score, step
        if score[:2] < baseline[:2]:
            declines += 1
        elif score[0] == 0 and baseline[0] == 0:
            declines += int(step >= 20000 and score[5] <= baseline[5])
        else:
            declines = 0
        if declines >= 2:
            stop_reason = "development_regression"
            break
    online_transitions = model.num_timesteps
    model.save_replay_buffer(args.run_dir / "replay_online.pkl")
    selected_step = best_step if best_online is not None and best_online >= baseline else 0
    if selected_step:
        model = SAC.load(args.run_dir / f"policy_{selected_step}", device="cpu")
    else:
        model = SAC.load(args.run_dir / "policy_before_online", device="cpu")
    source = f"online_{selected_step}" if selected_step else "before_online"
    existing, unseen, cases = ("selected_random", "selected_near", near_cases) if args.validate_random else (
        "selected_near", "selected_random", random_cases)
    (args.run_dir / f"{existing}.json").write_bytes((args.run_dir / f"{source}.json").read_bytes())
    evaluate(model, env, cases, args.run_dir, unseen, traces=True)
    write_json(args.run_dir / "metrics.json", dict(stop_reason=stop_reason,
               online_transitions=online_transitions,
               selected_online_step=selected_step, best_online_step=best_step,
               selected_validation_trace_prefix=source,
               demonstration_transitions=len(demo_obs), supervised_updates=args.bc_updates))
    env.close()
    train_env.close()


if __name__ == "__main__":
    main()
