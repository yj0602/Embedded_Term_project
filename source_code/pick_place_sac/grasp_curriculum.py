"""Stage objectives for SAC. Only the reward and episode boundaries vary."""

import gymnasium as gym
import numpy as np

from .grasp_measurement import measure


def grasp_potentials(m, stage, geometry, weights):
    """Bounded state potentials. Only their change is rewarded, so cycles earn nothing.

    Every term rises along one route: level above the cube, point down, descend with
    open jaws, close, lift, then travel. Nothing here is sent to the policy.
    """
    tilt_quality = 0.5 * np.clip(1 - m.tilt / 1.6, 0, 1) + 0.5 * np.exp(-(m.tilt / 0.40) ** 2)
    yaw_quality = (1.0 + np.cos(4.0 * m.yaw_error)) / 2.0
    orientation = tilt_quality * (0.60 + 0.40 * yaw_quality)
    above, low = geometry["pregrasp_height_m"], geometry["grasp_height_m"]
    # How far the pose is ready for a vertical descent, independent of height.
    centered = float(np.exp(-(m.lateral / 0.018) ** 2)) * float(np.exp(-(m.tilt / 0.60) ** 2)) * (0.5 + 0.5 * yaw_quality)
    if stage == 1:
        distance = m.pregrasp_distance
        descent = 0.0
    else:
        # Being below the pregrasp height is only an error while off centre.
        vertical = max(m.height - above, 0) + (1 - centered) * max(above - m.height, 0)
        distance = float(np.hypot(m.lateral, vertical))
        descent = float(np.clip((above - m.height) / (above - low), 0, 1)) * centered
    near = float(np.exp(-distance / 0.060))
    open_quality = np.exp(-((m.opening - geometry["open_target_rad"]) / 0.12) ** 2)
    hold_quality = np.exp(-((m.opening - geometry["grasp_target_rad"]) / 0.12) ** 2)
    carrying = float(m.bilateral and m.airborne)
    lift = float(np.clip(m.clearance / 0.045, 0, 1))
    # Lowering over the goal keeps its lift credit while travelling elsewhere does not.
    over_goal = float(np.exp(-(m.goal_distance / 0.025) ** 2)) if stage >= 4 else 0.0
    return {
        "tcp_progress": weights["tcp_progress"] * np.exp(-distance / 0.055),
        "orientation": weights["orientation"] * orientation * (0.4 + 0.6 * near),
        # Opening matters until the jaws surround the cube. Closing matters only there.
        "jaw_readiness": weights["jaw_readiness"] * (1.0 - descent ** 4) * open_quality * near,
        "closing": weights.get("closing", 0.0) * descent ** 4 * hold_quality,
        "descent": weights.get("descent", 0.0) * descent,
        "bilateral": weights["bilateral"] * float(m.bilateral and stage >= 2) * centered,
        "lift_height": weights["lift_height"] * max(lift, over_goal) * carrying * float(stage >= 3),
        "goal_progress": weights.get("goal_progress", 0.0) * carrying * float(stage >= 4)
        * float(np.clip(1 - m.goal_distance / 0.11, 0, 1)),
    }


class GraspCurriculumEnv(gym.Wrapper):
    """Use stage metrics as privileged info, without changing the 33D observation."""

    def __init__(self, env, number, config):
        super().__init__(env)
        self.config = config
        self.set_stage(number)
        self.geometry = config["geometry"]
        self.weights = config["reward"]
        self.fixed = np.asarray(config["fixed_spawn"], dtype=float)
        self.rng = np.random.default_rng()

    def set_stage(self, number):
        """Takes effect at the next reset."""
        self.number = number
        self.stage = self.config["stages"][number - 1]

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
        self.potential = grasp_potentials(self.previous, self.number, self.geometry, self.weights)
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

        before = self.potential
        # A supported set-down completes these terms. Releasing must not repay them.
        after = before if self.number >= 4 and info["placed"] else grasp_potentials(m, self.number, geo, weights)
        self.previous, self.potential = m, after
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
