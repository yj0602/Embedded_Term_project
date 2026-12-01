"""Stage objectives for SAC. Only the reward and episode boundaries vary."""

import gymnasium as gym
import numpy as np

from .grasp_measurement import measure


def grasp_potentials(m, stage, geometry, weights):
    # Decay around calibrated targets. These are potentials, so opening and
    # closing repeatedly, or retreating and returning, does not earn a bonus.
    distance = m.pregrasp_distance if stage == 1 else m.grasp_distance
    tilt_quality = np.exp(-(m.tilt / 0.55) ** 2)
    yaw_quality = (1.0 + np.cos(4.0 * m.yaw_error)) / 2.0
    orientation = tilt_quality * (0.50 + 0.50 * yaw_quality)
    grasp_window = float(np.exp(-(m.grasp_distance / 0.022) ** 2)) * orientation
    if stage == 1:
        readiness = np.exp(-((m.opening - geometry["open_target_rad"]) / 0.12) ** 2)
    else:
        hold_quality = np.exp(-((m.opening - geometry["grasp_target_rad"]) / 0.055) ** 2)
        open_quality = np.exp(-((m.opening - geometry["open_target_rad"]) / 0.12) ** 2)
        readiness = (1.0 - grasp_window) * open_quality + grasp_window * hold_quality
    return {
        "tcp_progress": weights["tcp_progress"] * np.exp(-distance / 0.055),
        "orientation": weights["orientation"] * orientation * np.exp(-distance / 0.060),
        "jaw_readiness": weights["jaw_readiness"] * readiness * np.exp(-distance / 0.060),
        "bilateral": weights["bilateral"] * float(m.bilateral and stage >= 2) * grasp_window,
        "lift_height": weights["lift_height"] * np.clip(m.clearance / 0.045, 0, 1)
        * float(m.bilateral and m.airborne and stage >= 3),
    }


class GraspCurriculumEnv(gym.Wrapper):
    """Use stage metrics as privileged info, without changing the 33D observation."""

    def __init__(self, env, number, config):
        super().__init__(env)
        self.number = number
        self.stage = config["stages"][number - 1]
        self.geometry = config["geometry"]
        self.weights = config["reward"]
        self.fixed = np.asarray(config["fixed_spawn"], dtype=float)
        self.rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        opts = dict(options or {})
        opts.pop("diagnostic_spawn", None)
        if self.number < 6:
            half = np.asarray(self.stage.get("half_range", [0, 0, 0]), dtype=float)
            opts["diagnostic_spawn"] = self.fixed + self.rng.uniform(-half, half)
        obs, info = self.env.reset(seed=seed, options=opts)
        self.initial_xy = np.asarray(info["initial_spawn"][:2])
        self.gate = {key: False for key in ("approach", "alignment", "grasp", "lift")}
        self.dwell = dict.fromkeys(("alignment", "grasp", "lift"), 0)
        self.ik_streak = self.collision_streak = 0
        self.previous = measure(self.unwrapped, self.initial_xy, self.geometry)
        self.closest = self.previous.pregrasp_distance
        self.best_pose_error = self.pose_error(self.previous)
        return obs, info

    def pose_error(self, m):
        return (m.pregrasp_distance if self.number == 1 else m.grasp_distance) + 0.02 * (m.tilt + m.yaw_error)

    def step(self, action):
        obs, official_reward, terminated, truncated, info = self.env.step(action)
        dt = self.unwrapped.model.opt.timestep
        ticks = info["decision_physics_ticks"]
        elapsed = ticks * dt
        m = measure(self.unwrapped, self.initial_xy, self.geometry, info)
        geo = self.geometry
        weights = self.weights
        clear = not info["interference"]
        self.closest = min(self.closest, m.pregrasp_distance)
        self.best_pose_error = min(self.best_pose_error, self.pose_error(m))
        self.gate["approach"] |= m.pregrasp_distance <= geo["approach_tolerance_m"]
        aligned = (
            m.pregrasp_distance <= geo["approach_tolerance_m"] and m.tilt <= np.deg2rad(geo["tilt_tolerance_deg"])
            and m.yaw_error <= np.deg2rad(geo["yaw_tolerance_deg"]) and m.opening >= geo["open_min_rad"]
            and m.cube_shift <= geo["max_cube_shift_m"] and clear
        )
        grasp = info["bilateral_physics_ticks"] == ticks and clear
        lifted = (grasp and info["unsupported_physics_ticks"] == ticks
                  and info["minimum_clearance_m"] >= geo["floor_lift_m"])
        stable = {"alignment": aligned, "grasp": grasp, "lift": lifted}
        bonuses = {}
        for key, condition in stable.items():
            self.dwell[key] = self.dwell[key] + ticks if condition else 0
            reached = self.dwell[key] * dt + 1e-9 >= geo[f"{key}_hold_s"]
            enabled = self.number >= {"alignment": 1, "grasp": 2, "lift": 3}[key]
            bonuses[key] = weights[f"{key}_bonus"] if reached and not self.gate[key] and enabled else 0.0
            self.gate[key] |= reached
        target = ("alignment", "grasp", "lift")[self.number - 1] if self.number <= 3 else None
        achieved = self.gate[target] if target else bool(info["is_success"])
        rejected = bool(info["commands_rejected"])
        self.ik_streak = self.ik_streak + ticks if rejected else 0
        self.collision_streak = self.collision_streak + ticks if not clear else 0
        reason = info["end_reason"]
        if target and not (terminated or truncated):
            if achieved:
                terminated, reason = True, f"stage_{target}"
            elif self.collision_streak * dt >= weights["collision_abort_s"]:
                terminated, reason = True, "sustained_collision"
            elif self.ik_streak * dt >= weights["ik_abort_s"]:
                terminated, reason = True, "stalled_ik"
            elif m.cube_shift > geo["max_cube_shift_m"] and not (self.number == 3 and self.gate["grasp"]):
                terminated, reason = True, "cube_pushed"
            elif info["physics_time_s"] >= self.stage["episode_s"] - 1e-9:
                truncated, reason = True, "stage_time_limit"

        before = grasp_potentials(self.previous, self.number, geo, weights)
        after = grasp_potentials(m, self.number, geo, weights)
        self.previous = m
        terms = {key: float(after[key] - value) for key, value in before.items()}
        terms.update({f"{key}_once": value for key, value in bonuses.items()})
        terms.update(
            time=-weights["time_per_s"] * elapsed,
            interference=-weights["collision_per_s"] * elapsed * (not clear),
            ik=-weights["ik_per_s"] * elapsed * rejected,
            saturation=-weights["saturation_per_s"] * elapsed * float(np.mean(np.maximum(np.abs(action[:5]) - 0.90, 0))),
            early_failure=-weights["failure_cost"] * (terminated and not achieved),
            placement=float(official_reward) if target is None else 0.0,
        )
        info.update(
            stage=self.number, stage_success=bool(achieved), stage_end=reason, stage_metrics=self.gate.copy(),
            closest_pregrasp_m=self.closest, best_pose_error_m=self.best_pose_error,
            reward_terms=terms,
        )
        return obs, float(sum(terms.values())), terminated, truncated, info


class Promotion:
    """A low-performing interval resets consecutive qualifying checks."""

    def __init__(self, threshold, confirmations):
        self.threshold = threshold
        self.confirmations = confirmations
        self.qualified = 0

    def observe(self, deterministic, pass_fraction):
        self.qualified = self.qualified + 1 if deterministic and pass_fraction >= self.threshold else 0
        return self.qualified >= self.confirmations
