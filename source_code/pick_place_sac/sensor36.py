"""Versioned 36-input sensor representation (sensor36_v1), demonstration replay, BC and standard SAC.

Every input is a causal function of the stream of the existing 33 measured values (`PolicyObservation`,
unchanged, also produced on hardware by `policy_adapter`). The only memory is the last camera detection,
the measured TCP when it arrived and the time since then. Simulator truth (cube pose after occlusion,
contacts, task stage) enters only the reward, the success judgement and the diagnostics.

Inputs (36):
  0-5   joint positions, normalized to the joint limits            (33D obs 0-5)
  6-11  joint velocities / velocity scale                          (33D obs 6-11)
  12-17 applied target minus measured joint position, x4           (from 33D obs 0-5, 12-17)
  18-20 FK TCP position, normalized to the workspace               (33D obs 18-20)
  21-23 FK approach axis                                           (33D obs 21-23)
  24-25 last detected cube XY minus current TCP XY, /0.05 m        (latched 33D obs 24-25)
  26-27 last detected cube sin/cos(4 yaw)                          (latched 33D obs 26-27)
  28-29 goal XY minus current TCP XY, /0.10 m                      (33D obs 18-19, 28-29)
  30    detection fresh (camera result within the age limit)       (33D obs 30)
  31    seconds since the last detection / 3, -1 before any        (counted control periods)
  32-34 TCP XYZ displacement since the last detection, /0.05 m     (latched TCP)
  35    remaining episode time                                     (33D obs 32)
Outputs: the project's six actions (XYZ, wrist flex, wrist roll, gripper), unchanged.
"""

from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC

from .improved_reward import ImprovedReward, ShapingState, yaw_error
from .inference import ACTION_SIZE, normalized_vector
from .policy_env import PolicyPickPlaceEnv
from .real_robot_ik import DRIVER_SPEED_LIMITS_RAD_S
from .robust_eval import limit_rates
from .sensor36_curriculum import FIXED_SPAWN, HAND_STARTS, STAGES, set_training_pose
from .student_pilot import PairedEnv

CONTRACT = "pick-place-sensor36-v1-action6"
SIZE = 36
FLAGS = ("aligned", "steady_grasp", "lifted", "carried", "placed", "released", "is_success")
CAPS = np.asarray(DRIVER_SPEED_LIMITS_RAD_S, dtype=float)
NET = dict(pi=[128, 128], qf=[256, 256])


def _denorm(values, low, high):
    return low + (np.asarray(values, dtype=float) + 1) * (high - low) / 2


@dataclass(frozen=True)
class Profile:
    """Normalization constants; on hardware these are the same calibration values as the 33D adapter."""
    workspace: tuple
    joint_low: tuple
    joint_high: tuple
    target_xy: tuple
    period_s: float

    @classmethod
    def from_env(cls, env):
        c = env.controller
        return cls(tuple(tuple(map(float, row)) for row in c.workspace), tuple(map(float, c.low)),
                   tuple(map(float, c.high)), tuple(map(float, env.target_center_xy_m)),
                   float(env.control_period_s))


class Sensor36Features:
    """Causal 33 -> 36 map with a latched last detection. Call reset() per episode, update() per step."""

    def __init__(self, profile):
        self.profile = profile
        self.ws = np.asarray(profile.workspace, dtype=float)
        self.low = np.asarray(profile.joint_low, dtype=float)
        self.high = np.asarray(profile.joint_high, dtype=float)
        self.target = np.asarray(profile.target_xy, dtype=float)
        self.reset()

    def reset(self):
        self.seen = False
        self.cube = np.zeros(2)
        self.yaw = np.zeros(2)
        self.tcp_at = np.zeros(3)
        self.since_s = 0.0
        self.previous_age = None

    def update(self, obs):
        obs = np.asarray(obs, dtype=float)
        if obs.shape != (33,) or not np.isfinite(obs).all():
            raise ValueError("Expected 33 finite sensor values")
        q = _denorm(obs[:6], self.low, self.high)
        command = _denorm(obs[12:18], self.low, self.high)
        tcp = _denorm(obs[18:21], self.ws[:, 0], self.ws[:, 1])
        valid, age = obs[30] > .5, float(obs[31])
        # A new camera result resets the age; frames that repeat the same result keep the latched TCP.
        fresh = valid and (not self.seen or self.previous_age is None or age < self.previous_age - 1e-9)
        if fresh:
            self.seen = True
            self.cube = _denorm(obs[24:26], self.ws[:2, 0], self.ws[:2, 1])
            self.yaw = obs[26:28].copy()
            self.tcp_at = tcp.copy()
            self.since_s = 0.0
        elif self.seen:
            self.since_s += self.profile.period_s
        self.previous_age = age if valid else None
        known = float(self.seen)
        values = np.r_[
            obs[:12], 4 * (command - q), obs[18:24],
            known * (self.cube - tcp[:2]) / .05, known * self.yaw,
            (self.target - tcp[:2]) / .10, float(valid),
            min(self.since_s / 3, 1.) if self.seen else -1.,
            known * (tcp - self.tcp_at) / .05, obs[32],
        ]
        return np.clip(values, -4, 4).astype(np.float32)


class Sensor36Env(PairedEnv):
    """The S1 environment (same physics, reward and tracker) returning sensor36 observations."""

    def __init__(self, *, training_stage=None, **kwargs):
        if training_stage is not None and training_stage not in STAGES:
            raise ValueError(f"Unknown Sensor36 training stage {training_stage}")
        self.training_stage = training_stage
        if training_stage == 4:
            kwargs["spawn_radius"] = np.array([.030, .060, 0.])
        super().__init__(**kwargs)
        self.features = Sensor36Features(Profile.from_env(self))
        self.observation_space = gym.spaces.Box(-4.0, 4.0, shape=(SIZE,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        if self.training_stage in (1, 2, 3):
            options = {**(options or {}), "diagnostic_spawn": FIXED_SPAWN}
        self.features.reset()
        obs, info = super().reset(seed=seed, options=options)
        if self.training_stage in HAND_STARTS:
            set_training_pose(self, self.training_stage)
            self.features.reset()
            self.observation.reset()
            obs = self._observe()
        if self.training_stage is not None:
            info["curriculum_stage"] = STAGES[self.training_stage][0]
        return obs, info

    def _observe(self):
        return self.features.update(PolicyPickPlaceEnv._observe(self))


class ImprovedSensor36Env(Sensor36Env):
    """Replace the two basic distance rewards using simulation-only measurements."""

    def __init__(self, *, reward_mode="improved", **kwargs):
        super().__init__(**kwargs)
        self.improved_mode = reward_mode
        self.improved_reward = ImprovedReward(exploration=reward_mode == "improved_v2")
        self._sample_reward_contacts = self.improved_reward.contact_sample

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.improved_reward.reset(self._shaping_state())
        info["reward_mode"] = self.improved_mode
        return obs, info

    def _shaping_state(self):
        center, lowest, cube_rotation, _ = self._physical_snapshot()
        tcp, tcp_rotation = self.robot.eef_position(), self.robot.eef_rotation()
        cube_yaw = np.arctan2(cube_rotation[1, 0], cube_rotation[0, 0])
        jaw_yaw = np.arctan2(tcp_rotation[1, 2], tcp_rotation[0, 2])
        radial = np.arctan2(center[1], center[0])
        direction = radial + (cube_yaw - radial + np.pi / 4) % (np.pi / 2) - np.pi / 4
        config = self.controller.config
        grasp_xy = center[:2] - config["reward"]["grasp_offset_m"] * np.array([np.cos(direction), np.sin(direction)])
        grasp_z = self.surface_z_m + config["reward"]["grasp_height_above_surface_m"]
        error_xy = np.linalg.norm(tcp[:2] - grasp_xy)
        error_z = abs(tcp[2] - grasp_z)
        contact = self.robot.contacts()
        force = min(contact["fixed_n"], contact["moving_n"])
        success = config["success"]
        threshold = success["bilateral_and_floor_force_n"]
        return ShapingState(
            cube_xy=tuple(center[:2]), cube_in_tcp=tuple(tcp_rotation.T @ (center - tcp)),
            grasp_distance=np.hypot(error_xy, error_z), grasp_xy_error=error_xy, grasp_z_error=error_z,
            yaw_error=yaw_error(jaw_yaw, cube_yaw), tilt=np.arccos(np.clip(-tcp_rotation[2, 0], -1, 1)),
            goal_distance=np.linalg.norm(center[:2] - self.target_center_xy_m), clearance=lowest - self.surface_z_m,
            weaker_force=force, bilateral_streak=self._bilateral_streak_ticks * self.model.opt.timestep,
            bilateral=force >= threshold, supported=contact["floor_n"] >= threshold,
            upright=cube_rotation[2, 2] >= np.cos(np.deg2rad(success["upright_deg"])), inside=self.tracker.inside,
            open_reached=self.controller.joint_positions()[-1] >= success["release_actual_rad"],
            robot_contact=contact["robot_cube_contact"], lifted=self.tracker.lifted, carried=self.tracker.carried,
        )

    def step(self, action):
        before = self._shaping_state() if self.tracker is not None else None
        obs, _, terminated, truncated, info = super().step(action)
        after = self._shaping_state()
        ticks = info["decision_physics_ticks"]
        held_in_air = (before.bilateral and not before.supported and after.bilateral and not after.supported
                       and info["bilateral_physics_ticks"] == info["unsupported_physics_ticks"] == ticks)
        reward, terms = self.improved_reward.evaluate(
            before, after, gripper_action=float(action[5]), elapsed_s=ticks * self.model.opt.timestep,
            held_in_air=held_in_air, base_terms=info["reward_terms"],
        )
        info.update(reward_mode=self.improved_mode, reward_terms=terms)
        return obs, reward, terminated, truncated, info


class Sensor36Policy:
    """Deployment interface of the existing adapter: reset() per trial, predict(obs33) once per 40 ms."""

    def __init__(self, model):
        if getattr(model, "sensor36_contract", None) != CONTRACT:
            raise ValueError("Not a sensor36 policy")
        self.model = model
        self.features = Sensor36Features(Profile(**{k: _tuples(v) for k, v in model.sensor36_profile.items()}))

    @classmethod
    def load(cls, path, device="cpu"):
        return cls(SAC.load(path, device=device))

    def reset(self):
        self.features.reset()

    def advance_time(self, elapsed_s):
        if self.features.seen:
            self.features.since_s += elapsed_s

    def predict(self, obs33):
        action, _ = self.model.predict(self.features.update(obs33), deterministic=True)
        return normalized_vector(action, ACTION_SIZE, "Action")


def _tuples(value):
    return tuple(_tuples(v) for v in value) if isinstance(value, (list, tuple)) else value


BASIC_TERMS = ("approach", "goal", "time", "interference", "success", "failure", "timeout")


class BasicLiftReward:
    """The basic reward plus the two existing lift terms of the shaped reward (same weights from the config):
    the one-time lift bonus and the clearance gain while both jaws hold the cube (capped height)."""

    mode = "shaped"

    def __init__(self, config):
        from .reward import PickPlaceReward

        self.inner = PickPlaceReward(config, "shaped")

    def evaluate(self, before, after, **kwargs):
        _, terms = self.inner.evaluate(before, after, **kwargs)
        kept = {k: v for k, v in terms.items() if k in BASIC_TERMS or k in ("lift", "lift_progress")}
        return float(sum(kept.values())), kept


def make_env(control, calibration, caps=CAPS, reward="shaped", *, training_stage=None):
    """reward='shaped': the existing expert reward (milestones, grasp timing, transport shaping).
    reward='basic': the project's basic reward only (TCP-cube and cube-goal distance, time, success, failure).
    reward='basic_lift': 'basic' plus the existing lift bonus and lift height progress terms.
    reward='improved': bounded approach, grasp, lift, transport and placement shaping.
    reward='improved_v2': the improved reward with reduced early exploration costs.
    Physics, observation and the success judgement are identical."""
    from .direct_sac import FastTopMaskDetector
    from .reward import PickPlaceReward

    improved = reward in ("improved", "improved_v2")
    if not improved and reward not in ("shaped", "basic", "basic_lift"):
        raise ValueError(f"Unknown Sensor36 reward {reward!r}")
    cal = json.loads(Path(calibration).read_text(encoding="utf-8"))
    cal["transport_shaping"] = True
    kwargs = dict(policy_config_path=control, calibration=cal if reward == "shaped" else None,
                  training_stage=training_stage)
    env = ImprovedSensor36Env(reward_mode=reward, **kwargs) if improved else Sensor36Env(**kwargs)
    if reward == "basic" or improved:
        env.reward_function = PickPlaceReward(env.controller.config["reward"], "basic")
    elif reward == "basic_lift":
        env.reward_function = BasicLiftReward(env.controller.config["reward"])
    env.detector = FastTopMaskDetector(env, env.controller.config["observation"])
    if caps is not None:
        limit_rates(env, caps)
    return env


def relabel(labels, xyz_limit=.5, eps=1e-3):
    """The approved S1 label fix (S1 `s1.py relabel`): gripper -> end of its ramp, xyz catch-up <= 0.5."""
    fixed = labels.copy()
    grip = fixed[:, 5]
    for t in range(len(grip) - 2, -1, -1):
        if abs(labels[t + 1, 5] - labels[t, 5]) > eps:
            grip[t] = grip[t + 1]
    peak = np.abs(fixed[:, :3]).max(axis=1, keepdims=True)
    fixed[:, :3] *= np.minimum(1., xyz_limit / np.maximum(peak, 1e-9))
    return fixed


class WarmStartSAC(SAC):
    """Standard SB3 SAC losses; the initial replay window is filled by the actor itself instead of uniform noise.

    Optional schedule only: the actor learning rate is 0 for the first `actor_delay` gradient updates (the fresh
    critic is fitted first) and `actor_lr` afterwards. The defaults leave SB3's single learning rate unchanged.
    """

    actor_delay = 0
    actor_lr = None
    # Optional behavior-cloning term (the project's DemonstrationRegularizedSAC pattern): each actor step also
    # applies demo_weight x clone_loss on a demonstration batch. The demonstrations never enter the replay buffer.
    demo_obs = None
    demo_actions = None
    demo_weight = 0.0

    def _excluded_save_params(self):
        return [*super()._excluded_save_params(), "demo_obs", "demo_actions"]

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        return super()._sample_action(0, action_noise, n_envs)

    def train(self, gradient_steps, batch_size=64):
        if self.demo_obs is None or not self.demo_weight:
            return super().train(gradient_steps, batch_size)
        from .expert_robust import clone_loss

        def add_imitation_gradient(optimizer, args, kwargs):
            index = torch.randint(len(self.demo_obs), (batch_size,))
            with torch.enable_grad():
                loss = clone_loss(self.actor, self.demo_obs[index], self.demo_actions[index])
                loss.mul(self.demo_weight).backward()

        hook = self.actor.optimizer.register_step_pre_hook(add_imitation_gradient)
        try:
            super().train(gradient_steps, batch_size)
        finally:
            hook.remove()

    def _update_learning_rate(self, optimizers):
        super()._update_learning_rate(optimizers)
        lr = 0.0 if self._n_updates < self.actor_delay else self.actor_lr
        if lr is not None:
            for group in self.actor.optimizer.param_groups:
                group["lr"] = lr


def new_model(env, *, std=.08, seed=0, cls=SAC, **kwargs):
    model = cls("MlpPolicy", env, policy_kwargs=dict(net_arch=NET), seed=seed, device="cpu", verbose=0, **kwargs)
    with torch.no_grad():
        model.actor.log_std.weight.zero_()
        model.actor.log_std.bias.fill_(math.log(std))
    model.sensor36_contract = CONTRACT
    model.sensor36_profile = asdict(Profile.from_env(env))
    return model


def deterministic_actions(model, obs):
    with torch.no_grad():
        return model.actor(torch.as_tensor(obs, dtype=torch.float32), deterministic=True).numpy()


def rollout(model, env, seed, spawn=None, *, deterministic=True):
    obs, info = env.reset(seed=seed, options={"diagnostic_spawn": spawn})
    flags = dict.fromkeys(FLAGS, False)
    total, steps, grip_after_lift, release_margin = 0.0, 0, 0.0, None
    half = env.target_side_length_m / 2
    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, term, trunc, info = env.step(action)
        total += reward
        steps += 1
        if info["lifted"]:
            grip_after_lift = max(grip_after_lift, float(info["robot_qpos_rad"][-1]))
        if info["released"] and release_margin is None:
            corners = env._physical_snapshot()[3]
            release_margin = float(1000 * (half - np.max(np.abs(corners[:, :2] - env.target_center_xy_m))))
        for key in FLAGS:
            flags[key] |= bool(info[key])
        if term or trunc:
            break
    return dict(seed=seed, **flags, time_s=round(float(env.data.time), 3), end_reason=info["end_reason"],
                steps=steps, reward=round(total, 3), max_grip_after_lift_rad=round(grip_after_lift, 4),
                release_margin_mm=None if release_margin is None else round(release_margin, 2))


def summarize(rows):
    counts = {key: int(sum(r[key] for r in rows)) for key in FLAGS}
    times = [r["time_s"] for r in rows if r["is_success"]]
    return dict(n=len(rows), **counts, stages="/".join(str(counts[k]) for k in FLAGS),
                mean_success_time_s=round(float(np.mean(times)), 3) if times else None)


def main():
    """Re-run the simulation evaluation of a sensor36 policy from the repository files."""
    import argparse

    from .train_robust_expert import HOME

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--seeds", default="36000-36029", help="first-last, or 'central' for the 3 central cases")
    parser.add_argument("--official", action="store_true", help="allow official Seeds 0-9 (final evaluation only)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.seeds == "central":
        cases = [(seed, list(map(float, spawn))) for seed, spawn in HOME]
    else:
        first, last = (int(v) for v in args.seeds.split("-"))
        cases = [(seed, None) for seed in range(first, last + 1)]
    if any(seed < 10 for seed, _ in cases) and not args.official:
        parser.error("Official Seeds 0-9 need --official (final evaluation only)")
    model = SAC.load(args.policy, device="cpu")
    if getattr(model, "sensor36_contract", None) != CONTRACT:
        parser.error("Not a sensor36 policy")
    env = make_env(args.control, args.calibration)
    try:
        rows = []
        for seed, spawn in cases:
            rows.append(rollout(model, env, seed, spawn))
            print(json.dumps(rows[-1]), flush=True)
    finally:
        env.close()
    summary = summarize(rows)
    print(json.dumps(summary), flush=True)
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(dict(policy=str(args.policy), summary=summary, episodes=rows), stream, indent=2)


if __name__ == "__main__":
    main()
