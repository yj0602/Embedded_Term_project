"""Stage objectives for SAC. Only the reward and episode boundaries vary."""

import gymnasium as gym
import mujoco
import numpy as np

from .grasp_measurement import measure


def close_readiness(m, geometry):
    """Fade closure credit between the grasp window and twice its tolerances."""
    if m.bilateral:
        return 1.0
    error = max(
        m.lateral / 0.006,
        abs(m.height - geometry["grasp_height_m"]) / 0.006,
        m.tilt / np.deg2rad(geometry["tilt_tolerance_deg"]),
        m.yaw_error / np.deg2rad(geometry["yaw_tolerance_deg"]),
    )
    return float(np.clip(2.0 - error, 0.0, 1.0))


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

    def __init__(self, env, number, config, *, training=False):
        super().__init__(env)
        # Only training episodes may begin away from the ready pose.
        self.starts = config.get("training_starts") if training else None
        reference = self.starts.get("reference_qpos_rad") if self.starts else None
        self.reference_qpos = None if reference is None else np.asarray(reference, dtype=float)
        self.reference_probability = self.starts.get("reference_probability", 1.0) if reference is not None else 0.0
        if self.reference_qpos is not None and (
            self.reference_qpos.shape != (6,) or not np.isfinite(self.reference_qpos).all()
            or not 0 <= self.reference_probability <= 1
        ):
            raise ValueError("A reference start needs six finite joint angles and a probability in [0, 1]")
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
        ready_obs = obs
        reference_start = False
        if self.starts and self.rng.random() < self.starts["probability"]:
            reference_start = (
                self.number == 2 and self.reference_probability > 0 and self.rng.random() < self.reference_probability
            )
            if reference_start:
                obs = self.start_at_reference()
            else:
                obs = self.start_near_cube(obs, info["initial_spawn"])
        self.initial_xy = np.asarray(info["initial_spawn"][:2])
        self.gate = {key: False for key in ("approach", "alignment", "grasp", "lift")}
        self.dwell = dict.fromkeys(("alignment", "grasp", "lift"), 0)
        self.ik_streak = self.collision_streak = 0
        self.previous = measure(self.unwrapped, self.initial_xy, self.geometry)
        self._near_grasp_ticks = 0
        self._first_decision = True
        self.grasp_diagnostics = dict(
            near_cube_start=obs is not ready_obs, initial_tcp_height_m=self.previous.height,
            reference_pose_start=reference_start,
            near_grasp_steps=0, near_grasp_closed_steps=0, max_cube_shift_m=0.0,
            longest_bilateral_contact_s=0.0, longest_valid_grasp_s=0.0,
            initial_near_grasp=self._near_grasp(self.previous), near_grasp_after_first=False,
            near_grasp_before_steps=0, near_grasp_retained_steps=0, longest_near_grasp_s=0.0,
            gripper_closed_steps=0, near_grasp_close_requested_steps=0, near_grasp_close_target_steps=0,
            near_grasp_valid_top_steps=0, min_near_grasp_opening_rad=None,
            first_grip_goal_rad=None, approach_steps=0, early_close_requests=0, approach_open_steps=0,
            approach_top_valid_steps=0,
        )
        self.potential = grasp_potentials(self.previous, self.number, self.geometry, self.weights)
        self.closest = self.previous.pregrasp_distance
        self.best_pose_error = self.pose_error(self.previous)
        return obs, info

    def start_at_reference(self):
        """Initialize an empty, clear pose at reset, before any SAC action."""
        raw = self.unwrapped
        data, ctl, pose = raw.data, raw.controller, self.reference_qpos
        if np.any(pose < ctl.low) or np.any(pose > ctl.high) or pose[-1] < self.geometry["open_min_rad"]:
            raise ValueError("Reference start must be within the configured limits and use open jaws")
        data.qpos[ctl.qpos_index] = pose
        data.ctrl[ctl.actuators] = pose
        mujoco.mj_forward(raw.model, data)
        _, state = raw._state()
        if state["cube_other_contacts"] or raw.robot.contacts()["interference"]:
            raise ValueError("Reference start must be contact-free")
        raw.observation.reset()
        return raw._observe()

    def start_near_cube(self, ready_obs, spawn, attempts=8):
        """Begin with an empty, contact-free hand near the cube. SAC supplies every action that follows.

        Returns the unchanged ready-pose observation when no sampled pose is clear.
        """
        raw, cfg = self.unwrapped, self.starts
        data, ctl = raw.data, raw.controller
        saved = data.qpos.copy(), data.ctrl.copy()
        x, y, yaw = spawn
        radial = np.arctan2(y, x)
        # The jaw direction nearest the arm, using the cube's quarter-turn symmetry.
        direction = radial + (yaw - radial + np.pi / 4) % (np.pi / 2) - np.pi / 4
        center = np.array([x, y]) - self.geometry["grasp_offset_m"] * np.array([np.cos(direction), np.sin(direction)])
        min_offset = cfg.get("min_xy_offset_m", 0.0)
        for _ in range(attempts):
            offset = self.rng.uniform(-cfg["xy_m"], cfg["xy_m"], 2)
            if min_offset and np.linalg.norm(offset) < min_offset:
                continue
            xy = center + offset
            height = self.rng.uniform(*cfg["height_m"])
            reach = np.arctan2(xy[1], xy[0])
            roll = 0.047 + direction - 1.3 * reach + self.rng.uniform(-cfg["roll_rad"], cfg["roll_rad"])
            flex = self.rng.uniform(*cfg["flex_rad"])
            joints, residual, rotation = raw.robot.solve_position_ik(
                [*xy, raw.surface_z_m + height], (flex, roll), arm_seed=[reach, 0.60, -0.45])
            target = np.r_[joints, flex, roll, self.rng.uniform(*cfg["opening_rad"])]
            if (residual > 0.001 or np.any(target < ctl.low) or np.any(target > ctl.high)
                    or np.arccos(np.clip(-rotation[2, 0], -1, 1)) > cfg["tilt_rad"]):
                continue
            data.qpos[ctl.qpos_index] = target
            data.ctrl[ctl.actuators] = target
            mujoco.mj_forward(raw.model, data)
            contacts = raw.robot.contacts()
            _, state = raw._state()
            if not contacts["interference"] and not state["cube_other_contacts"]:
                break
        else:
            data.qpos[:], data.ctrl[:] = saved
            mujoco.mj_forward(raw.model, data)
            return ready_obs
        raw.observation.reset()
        return raw._observe()

    def pose_error(self, m):
        return (m.pregrasp_distance if self.number == 1 else m.grasp_distance) + 0.02 * (m.tilt + m.yaw_error)

    def _near_grasp(self, m):
        return m.lateral <= 0.006 and abs(m.height - self.geometry["grasp_height_m"]) <= 0.006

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
        diagnostics = self.grasp_diagnostics
        # Compare measured closure at the true cube-relative grasp height.
        near_before = self._near_grasp(self.previous)
        near_grasp = self._near_grasp(m)
        retained = near_before and near_grasp
        self._near_grasp_ticks = self._near_grasp_ticks + ticks if retained else 0
        requested_grip = float(np.interp(action[-1], (-1, 1), self.unwrapped.controller.gripper_range))
        if self._first_decision:
            diagnostics["near_grasp_after_first"] = near_grasp
            diagnostics["first_grip_goal_rad"] = requested_grip
            self._first_decision = False
        before_readiness = close_readiness(self.previous, geo)
        if before_readiness == 0.0:
            diagnostics["approach_steps"] += 1
            diagnostics["early_close_requests"] += requested_grip < geo["open_min_rad"]
            diagnostics["approach_open_steps"] += m.opening >= geo["open_min_rad"]
            diagnostics["approach_top_valid_steps"] += bool(obs[30])
        diagnostics["gripper_closed_steps"] += m.opening <= 0.10
        diagnostics["near_grasp_before_steps"] += near_before
        diagnostics["near_grasp_retained_steps"] += retained
        diagnostics["longest_near_grasp_s"] = max(diagnostics["longest_near_grasp_s"], self._near_grasp_ticks * dt)
        diagnostics["near_grasp_close_requested_steps"] += near_before and requested_grip <= 0.10
        diagnostics["near_grasp_close_target_steps"] += near_before and float(info["command"]["targets_rad"][-1]) <= 0.10
        diagnostics["near_grasp_steps"] += near_grasp
        diagnostics["near_grasp_closed_steps"] += near_grasp and m.opening <= 0.10
        diagnostics["near_grasp_valid_top_steps"] += near_grasp and bool(obs[30])
        if near_grasp:
            prior_min = diagnostics["min_near_grasp_opening_rad"]
            diagnostics["min_near_grasp_opening_rad"] = m.opening if prior_min is None else min(prior_min, m.opening)
        diagnostics["max_cube_shift_m"] = max(diagnostics["max_cube_shift_m"], m.cube_shift)
        diagnostics["longest_bilateral_contact_s"] = max(
            diagnostics["longest_bilateral_contact_s"], info["longest_bilateral_contact_s"],
        )
        diagnostics["longest_valid_grasp_s"] = max(diagnostics["longest_valid_grasp_s"], self.dwell["grasp"] * dt)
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
            elif m.cube_shift > geo.get("push_abort_m", geo["max_cube_shift_m"]) and not (self.number == 3 and self.gate["grasp"]):
                terminated, reason = True, "cube_pushed"
            elif info["physics_time_s"] >= self.stage["episode_s"] - 1e-9:
                truncated, reason = True, "stage_time_limit"

        before = self.potential
        # A supported set-down completes these terms. Releasing must not repay them.
        after = before if self.number >= 4 and info["placed"] else grasp_potentials(m, self.number, geo, weights)
        self.previous, self.potential = m, after
        terms = {key: float(after[key] - value) for key, value in before.items()}
        approach_cost = weights.get("approach_grip_per_s", 0.0)
        grasp_open_cost = weights.get("grasp_open_per_s", 0.0)
        if self.number == 2 and (approach_cost or grasp_open_cost):
            open_min = geo["open_min_rad"]
            width = open_min - geo["grasp_target_rad"]
            requested_closure = np.clip((open_min - requested_grip) / width, 0.0, 1.0)
            measured_closure = np.clip((open_min - m.opening) / width, 0.0, 1.0)
            closure = 0.75 * requested_closure + 0.25 * measured_closure
            if approach_cost:
                terms["early_close"] = -approach_cost * elapsed * (1.0 - before_readiness) * closure
            if grasp_open_cost:
                terms["late_open"] = -grasp_open_cost * elapsed * before_readiness * (1.0 - closure)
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
        if terminated or truncated:
            info["grasp_diagnostics"] = diagnostics.copy()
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
