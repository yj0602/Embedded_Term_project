"""Simulation-only SAC expert inputs and contact-calibrated shaping.

The standard PolicyPickPlaceEnv, its 33D sensor contract and PlacementTracker
are untouched. Expert observations contain simulator truth and are not deployable.
"""

from dataclasses import replace
from functools import partial
from pathlib import Path

import gymnasium as gym
import numpy as np

from .policy_env import PolicyPickPlaceEnv


class ExpertPickPlaceEnv(PolicyPickPlaceEnv):
    """Full 30 s task with the ordinary reset, six actions and placement tracker."""

    def __init__(self, *, calibration=None, spawn_radius=None, **kwargs):
        super().__init__(detector=object(), reward_mode="shaped", **kwargs)
        self.calibration = calibration
        self.spawn_radius = spawn_radius
        self.observation_space = gym.spaces.Box(-4.0, 4.0, shape=(44,), dtype=np.float32)
        self._aligned = False
        self._steady_grasp = False

    def reset(self, *, seed=None, options=None):
        self._aligned = self._steady_grasp = False
        if self.spawn_radius is not None and (options or {}).get("diagnostic_spawn") is None:
            if seed is not None:
                self._np_random, self._np_random_seed = gym.utils.seeding.np_random(seed)
            spawn = np.array([.30, 0, 0]) + self.np_random.uniform(-1, 1, 3) * self.spawn_radius
            options = {**(options or {}), "diagnostic_spawn": spawn}
            seed = None
        return super().reset(seed=seed, options=options)

    def _geometry(self):
        center, bottom = self.robot.cube_geometry()
        tcp = self.robot.eef_position()
        rotation = self._base_rotation().T @ self.data.geom_xmat[self._cube].reshape(3, 3)
        cube_yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        radial = np.arctan2(center[1], center[0])
        grasp_yaw = radial + (cube_yaw - radial + np.pi / 4) % (np.pi / 2) - np.pi / 4
        grasp = center[:2] - .012 * np.array([np.cos(grasp_yaw), np.sin(grasp_yaw)])
        return tcp, center, bottom, cube_yaw, grasp - tcp[:2]

    def _observe(self):
        tcp, center, bottom, yaw, lateral = self._geometry()
        rotation = self.robot.eef_rotation()
        q = self.controller.joint_positions()
        command = self.data.ctrl[self.controller.actuators]
        contact = self.robot.contacts()
        threshold = self.controller.config["success"]["bilateral_and_floor_force_n"]
        tracker = self.tracker
        # Analytic relative features are scaled around the sizes of this task.
        values = np.r_[
            q, self.data.qvel[self.controller.qvel_index] / 4, (command - q) * 4,
            (tcp - [.30, 0, .035]) / [.06, .04, .035],
            rotation[:, 0], lateral / .03, (tcp[2] - bottom) / .03,
            (center[:2] - [.30, 0]) / [.04, .06],
            (self.target_center_xy_m - center[:2]) / .09,
            (bottom - self.surface_z_m) / .035, np.sin(4 * yaw), np.cos(4 * yaw),
            min(contact["fixed_n"], contact["moving_n"]) >= threshold,
            contact["floor_n"] >= threshold,
            min(self._bilateral_streak_ticks * self.model.opt.timestep / .20, 1),
            tracker.grasped, tracker.lifted, tracker.carried, tracker.placed, self._released,
            tracker.held_s / 2, float(self.data.time) / 10,
        ]
        return np.clip(values, -4, 4).astype(np.float32)

    def _readiness(self):
        tcp, _, bottom, _, lateral = self._geometry()
        height = tcp[2] - bottom
        if self.calibration is None:
            return 0.0
        low, high = self.calibration["contact_height_band_m"]
        height_error = max(low - height, height - high, 0)
        tilt = np.arccos(np.clip(-self.robot.eef_rotation()[2, 0], -1, 1))
        mismatch = np.linalg.norm(lateral) / .013 + height_error / .012 + max(tilt - .10, 0) / .42
        return float(np.exp(-mismatch ** 2))

    def _reward_state(self, snapshot, contacts):
        state = super()._reward_state(snapshot, contacts)
        if self.calibration is None:
            return state
        tcp, _, bottom, _, lateral = self._geometry()
        low, high = self.calibration["contact_height_band_m"]
        height = tcp[2] - bottom
        vertical_error = max(low - height, height - high, 0)
        return replace(state, grasp_pose_error_m=float(np.linalg.norm([*lateral, vertical_error])))

    def step(self, action):
        before = self._readiness()
        transport = self.calibration is not None and self.calibration.get("transport_shaping", False)
        if transport:
            _, cube_before, bottom_before, _, _ = self._geometry()
        obs, reward, terminated, truncated, info = super().step(action)
        tcp, cube_after, bottom_after, _, lateral = self._geometry()
        tilt = np.arccos(np.clip(-self.robot.eef_rotation()[2, 0], -1, 1))
        self._aligned |= np.linalg.norm(lateral) <= .012 and tilt <= .20 and tcp[2] >= self.surface_z_m + .012
        self._steady_grasp |= info["longest_bilateral_contact_s"] >= .20 - 1e-9
        info.update(aligned=bool(self._aligned), steady_grasp=bool(self._steady_grasp), close_readiness=before)
        if self.calibration is not None:
            elapsed = info["decision_physics_ticks"] * self.model.opt.timestep
            closure = (1 - float(action[-1])) / 2
            readiness = max(before, self._readiness())
            # Gate pregrasp shaping by actual contact history, then leave the normal task rewards active.
            timing = 0.0 if self.tracker.grasped else elapsed * (2 * readiness - 1) * closure
            cost = elapsed * (.75 * bool(info["interference"]) + .25 * bool(info["commands_rejected"]))
            info["reward_terms"].update(grasp_timing=timing, motion_cost=-cost)
            reward += timing - cost
        if transport:
            goal = self.target_center_xy_m
            distance_before = np.linalg.norm(cube_before[:2] - goal)
            distance_after = np.linalg.norm(cube_after[:2] - goal)
            engaged = info["bilateral_physics_ticks"] > 0
            elevated = max(bottom_before, bottom_after) - self.surface_z_m > .008
            carry = 55.0 * (distance_before - distance_after) if engaged and elevated else 0.0
            lost = -2.5 * bool(info["contact_loss_events"])
            lower = 20.0 * (bottom_before - bottom_after) if (
                engaged and info["carried"] and max(distance_before, distance_after) < .012
            ) else 0.0
            info["reward_terms"].update(transport_progress=carry, airborne_grip_loss=lost, lowering=lower)
            reward += carry + lost + lower
        return obs, reward, terminated, truncated, info


def expert_factory(control_path, calibration, spawn_radius=None):
    return partial(ExpertPickPlaceEnv, policy_config_path=Path(control_path),
                   calibration=calibration, spawn_radius=spawn_radius)
