"""Feature extraction and physical evaluation for privileged simulation experts."""

import csv
from pathlib import Path

import numpy as np
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.sac.policies import Actor, SACPolicy
import torch

from .expert_env import ExpertPickPlaceEnv
from .pipeline import write_json


MILESTONES = ("approach", "aligned", "steady_grasp", "lifted", "carried", "placed", "released", "is_success")


class BoundedNoiseActor(Actor):
    """Bound the Gaussian distribution during training while preserving its mean."""

    def get_action_dist_params(self, obs):
        mean, log_std, distribution = super().get_action_dist_params(obs)
        return mean, log_std.clamp(float(np.log(.006)), float(np.log(.028))), distribution


class BoundedExplorationPolicy(SACPolicy):
    def make_actor(self, features_extractor=None):
        kwargs = self._update_features_extractor(self.actor_kwargs, features_extractor)
        return BoundedNoiseActor(**kwargs).to(self.device)


class ExpertFeatures(BaseFeaturesExtractor):
    """Preserve 44 inputs and resolve fine relative geometry near the object."""

    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=56)

    def forward(self, obs):
        x = .30 + .04 * obs[:, 27]
        y = .06 * obs[:, 28]
        bearing = torch.atan2(y, x)
        folded_yaw = torch.atan2(obs[:, 32], obs[:, 33]) / 4
        previous_roll = obs[:, 4] + .25 * obs[:, 16]
        skew = folded_yaw - bearing - previous_roll
        # No values here are commands. The actor learns all six outputs.
        local = torch.stack((
            torch.tanh(5 * obs[:, 24]), torch.tanh(5 * obs[:, 25]),
            torch.tanh(5 * (obs[:, 26] - .46)),
            torch.tanh(9 * obs[:, 29]), torch.tanh(9 * obs[:, 30]),
            torch.tanh(4 * obs[:, 31]),
            torch.sin(4 * skew), torch.cos(4 * skew), folded_yaw,
            bearing, torch.tanh(6 * (1 + obs[:, 23])),
            torch.tanh(12 * (obs[:, 5] - .16)),
        ), dim=1)
        return torch.cat((obs, local), dim=1)


class PlacementFeatures(ExpertFeatures):
    """Expose the approximate upright footprint margins to the learned actor."""

    def __init__(self, observation_space):
        super().__init__(observation_space)
        self._features_dim = 59

    def forward(self, obs):
        yaw = torch.atan2(obs[:, 32], obs[:, 33]) / 4
        half_extent = .0125 * (yaw.cos().abs() + yaw.sin().abs())
        margins = .025 - half_extent[:, None] - .09 * obs[:, 29:31].abs()
        minimum = margins.amin(dim=1, keepdim=True)
        scaled = torch.cat((margins, minimum), dim=1).div(.005).tanh()
        return torch.cat((super().forward(obs), scaled), dim=1)


class ReleaseAwareExpertEnv(ExpertPickPlaceEnv):
    """Score premature closing during the existing release and hold conditions."""

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        p = info["placement"]
        success_cfg = self.controller.config["success"]
        eligible = (info["placed"] and p["inside"] and not p["robot_contact"]
                    and p["floor_n"] >= success_cfg["bilateral_and_floor_force_n"])
        cost = 0.0
        if eligible:
            requested = np.interp(float(action[-1]), [-1, 1], self.controller.gripper_range)
            opening = min(requested, info["robot_qpos_rad"][-1])
            shortfall = max(0., success_cfg["release_actual_rad"] + .004 - opening)
            seconds = info["decision_physics_ticks"] * self.model.opt.timestep
            cost = 6. * seconds * min(shortfall / .024, 1.)
        info["reward_terms"]["release_open_cost"] = -cost
        return obs, reward - cost, term, trunc, info


def actor_mean(actor, obs):
    return actor.mu(actor.latent_pi(actor.extract_features(obs, actor.features_extractor)))


def clone_loss(actor, observations, actions):
    mean = actor_mean(actor, observations)
    raw_target = torch.atanh(actions.clamp(-.99, .998))
    weights = mean.new_tensor([2., 2., 3., 1.25, 1.5, 1.75])
    raw = torch.nn.functional.smooth_l1_loss(mean, raw_target, reduction="none", beta=.15)
    deterministic = (mean.tanh() - actions).square()
    return ((raw + 1.5 * deterministic) * weights).mean()


def run_case(model, env, seed, spawn, trace=None, *, critic=False):
    obs, reset = env.reset(seed=seed, options={"diagnostic_spawn": spawn})
    assert not reset["cube_other_contacts"]
    np.testing.assert_array_equal(env.controller.joint_positions(), env._ready_qpos)
    path, flags, returns, timings = [], {key: False for key in MILESTONES}, {}, {}
    peak = peak_contact = 0.0
    min_lateral = np.inf
    yaw_at_contact = None
    rejects = steps = contacts_lost = 0
    rewards, qs = [], []
    while True:
        action, _ = model.predict(obs, deterministic=True)
        if critic:
            with torch.no_grad():
                so = torch.as_tensor(obs).reshape(1, -1)
                sa = torch.as_tensor(action).reshape(1, -1)
                qs.append(min(q.item() for q in model.critic(so, sa)))
        obs, reward, term, trunc, info = env.step(action)
        steps += 1
        rejects += bool(info["commands_rejected"])
        contacts_lost += info["contact_loss_events"]
        tcp, _, bottom, yaw, lateral = env._geometry()
        distance = float(np.linalg.norm(lateral))
        min_lateral = min(min_lateral, distance)
        rotation = env.robot.eef_rotation()
        tilt = float(np.arccos(np.clip(-rotation[2, 0], -1, 1)))
        jaw_yaw = np.arctan2(rotation[1, 2], rotation[0, 2])
        yaw_error = float((jaw_yaw - yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        if yaw_at_contact is None and info["grasped"]:
            yaw_at_contact = yaw_error
        current = {k: bool(info[k]) for k in MILESTONES if k != "approach"}
        current["approach"] = distance <= .025 and tcp[2] >= env.surface_z_m + .010
        for key in MILESTONES:
            if current[key] and not flags[key]:
                flags[key] = True
                timings[key] = info["physics_time_s"]
        for key, value in info["reward_terms"].items():
            returns[key] = returns.get(key, 0.0) + value
        rewards.append(reward)
        peak = max(peak, bottom - env.surface_z_m)
        peak_contact = max(peak_contact, info["longest_bilateral_contact_s"])
        if trace is not None:
            p = info["placement"]
            _, _, cube_rotation, corners = env._physical_snapshot()
            margin = env.target_side_length_m / 2 - float(np.abs(corners[:, :2] - env.target_center_xy_m).max())
            path.append(dict(time_s=info["physics_time_s"], tcp_x=tcp[0], tcp_y=tcp[1], tcp_z=tcp[2],
                             cube_x=p["cube_center_m"][0], cube_y=p["cube_center_m"][1], bottom=bottom,
                             cube_yaw=yaw, yaw_error=yaw_error, lateral_m=distance, tilt_rad=tilt,
                             bilateral_s=info["longest_bilateral_contact_s"], hold_s=info["held_s"],
                             footprint_margin_m=margin, ik_rejected=int(bool(info["commands_rejected"])),
                             grip_rad=info["robot_qpos_rad"][-1], **{f"a{i}": a for i, a in enumerate(action)},
                             floor_n=p["floor_n"], robot_cube_contact=p["robot_contact"],
                             upright_cos=cube_rotation[2, 2],
                             **current, reward=reward, **{f"reward_{k}": v for k, v in info["reward_terms"].items()},
                             **({"critic_min_q": qs[-1]} if critic else {})))
        if term or trunc:
            break
    if path:
        columns = list(dict.fromkeys(k for row in path for k in row))
        with Path(trace).open("x", newline="", encoding="utf-8") as file:
            out = csv.DictWriter(file, fieldnames=columns)
            out.writeheader()
            out.writerows(path)
    discounted = np.power(float(model.gamma), np.arange(steps)) @ np.asarray(rewards)
    return dict(seed=seed, spawn=reset["initial_spawn"], **flags, phase_times=timings,
                official_grasp=bool(info["grasped"]), outcome=info["end_reason"],
                time_s=info["physics_time_s"], hold_s=env.tracker.longest_hold_s,
                max_bilateral_s=peak_contact, max_clearance_m=peak, min_lateral_m=min_lateral,
                contact_yaw_error_rad=yaw_at_contact, ik_rate=rejects / steps,
                contact_losses=int(contacts_lost), return_total=float(sum(rewards)),
                discounted_environment_return=float(discounted),
                initial_critic_q=qs[0] if qs else None,
                reward_terms={key: float(value) for key, value in returns.items()})


def evaluate(model, env, cases, path, *, traces=False):
    path = Path(path)
    rows = [run_case(model, env, seed, spawn, path.with_name(f"{path.stem}_{seed}_trace.csv")
                     if traces else None) for seed, spawn in cases]
    counts = {key: sum(row[key] for row in rows) for key in MILESTONES}
    write_json(path, {"episodes": rows, "counts": counts})
    print(path.stem, len(rows), counts, flush=True)
    return counts
