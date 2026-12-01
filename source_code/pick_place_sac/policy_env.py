"""Continuous-action Pick-and-place environment with separate sensing and scoring."""

from dataclasses import asdict

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .action_control import ActionController
from .diagnostics import DiagnosticControl
from .env import PickPlaceEnv
from .observation import PolicyObservation, TopMaskDetector
from .reward import PickPlaceReward, RewardState
from .success import PlacementTracker, bottom_face


class PolicyPickPlaceEnv(PickPlaceEnv):
    """Six policy actions by default. The five-action comparison remains available."""

    def __init__(
        self, *, action_dim=6, policy_config_path=None, reward_mode=None,
        detector=None, control_period_s=None, **kwargs,
    ):
        super().__init__(**kwargs)
        self.robot = DiagnosticControl(self)
        self.controller = ActionController(self.robot, action_dim, policy_config_path)
        if np.any(self._ready_qpos < self.controller.low) or np.any(self._ready_qpos > self.controller.high):
            raise ValueError("The ready pose does not fit the policy joint limits")
        self.action_space = spaces.Box(-1.0, 1.0, shape=(action_dim,), dtype=np.float32)
        cfg = self.controller.config
        self.observation = PolicyObservation(self.controller, self.target_center_xy_m, self.max_physics_time_s, cfg["observation"])
        self.detector = TopMaskDetector(self, cfg["observation"]) if detector is None else detector
        self.observation_space = self.observation.space
        self.reward_function = PickPlaceReward(cfg["reward"], reward_mode)
        self._board = np.asarray(cfg["failure"]["board_xy_m"], dtype=float)
        self._drop_margin_m = float(cfg["failure"]["drop_below_floor_m"])
        if (
            self._board.shape != (2, 2) or not np.isfinite(self._board).all()
            or not np.all(self._board[:, 0] < self._board[:, 1])
            or not np.isfinite(self._drop_margin_m) or self._drop_margin_m <= 0
        ):
            raise ValueError("Invalid policy episode failure limits")
        dt = self.model.opt.timestep
        default_period = cfg["control_period_s"] if action_dim == 6 else cfg["five_dim"]["control_period_s"]
        period = default_period if control_period_s is None else control_period_s
        if not np.isfinite(period) or period < dt:
            raise ValueError("Policy control period must cover at least one physics step")
        self._control_ticks = round(period / dt)
        if not np.isclose(period, self._control_ticks * dt, rtol=0, atol=1e-9):
            raise ValueError("Policy control period must use whole physics steps")
        self.control_period_s = self._control_ticks * dt
        self.metadata = {**self.metadata, "render_fps": max(1, round(1 / period))}
        self.tracker = None
        self._failure = ""

    def _observe(self):
        return self.observation.build(
            time_s=float(self.data.time), q=self.controller.joint_positions(),
            qvel=self.data.qvel[self.controller.qvel_index],
            command=self.data.ctrl[self.controller.actuators],
            tcp_xyz=self.robot.eef_position(), approach_axis=self.robot.eef_rotation()[:, 0],
            detector=self.detector,
        )

    def _physical_snapshot(self):
        center, lowest = self.robot.cube_geometry()
        rotation = self._base_rotation().T @ self.data.geom_xmat[self._cube].reshape(3, 3)
        corners = bottom_face(center, rotation, self.model.geom_size[self._cube])
        return center, lowest, rotation, corners

    def _reward_state(self, snapshot, contacts):
        center, lowest, rotation, corners = snapshot
        tcp = self.robot.eef_position()
        tcp_rotation = self.robot.eef_rotation()
        tracker = self.tracker
        cube_yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        jaw_yaw = np.arctan2(tcp_rotation[1, 2], tcp_rotation[0, 2])
        alignment = 1 + tcp_rotation[2, 0] + 0.5 * (1 - np.cos(4 * (jaw_yaw - cube_yaw)))
        excess = np.maximum(0, np.abs(corners[:, :2] - self.target_center_xy_m) - self.target_side_length_m / 2)
        threshold = self.controller.config["success"]["bilateral_and_floor_force_n"]
        return RewardState(
            float(np.linalg.norm(tcp - center)), float(np.linalg.norm(center[:2] - self.target_center_xy_m)),
            float(alignment), lowest - self.surface_z_m, float(np.max(excess)),
            tracker.longest_hold_s, tracker.grasped, tracker.lifted, tracker.carried, tracker.placed,
            min(contacts["fixed_n"], contacts["moving_n"]) >= threshold,
        )

    def reset(self, *, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        self.tracker = PlacementTracker(
            self.target_center_xy_m, self.target_side_length_m, self.success_hold_time_s,
            self.max_physics_time_s, initial_clean=not info["cube_other_contacts"],
        )
        self._failure = ""
        self.observation.reset()
        reset_detector = getattr(self.detector, "reset", None)
        if reset_detector is not None:
            reset_detector()
        info.update(is_success=False, is_failure=False, reward_mode=self.reward_function.mode)
        return self._observe(), info

    def step(self, action):
        tracker = self.tracker
        if tracker is None or tracker.terminated or tracker.truncated or self._failure:
            raise gym.error.ResetNeeded("Call reset before stepping a new episode")
        command = self.controller.apply(action)
        start_time = float(self.data.time)
        before = self._reward_state(self._physical_snapshot(), self.robot.contacts())
        success_config = self.controller.config["success"]
        threshold = success_config["bilateral_and_floor_force_n"]
        upright_cos = np.cos(np.deg2rad(success_config["upright_deg"]))
        interference = set()
        touched_cube = False
        jaw_geoms = set()
        prev_q = self.controller.joint_positions()
        max_substep_joint_delta = 0.0
        min_margin = float("inf")
        for _ in range(self._control_ticks):
            deadline = self._advance_ticks(1)
            contacts = self.robot.contacts()
            interference.update(contacts["interference"])
            touched_cube |= contacts["robot_cube_contact"]
            jaw_geoms.update(contacts["fixed_geoms"] | contacts["moving_geoms"])
            q = self.controller.joint_positions()
            max_substep_joint_delta = max(max_substep_joint_delta, float(np.max(np.abs(q - prev_q))))
            min_margin = min(min_margin, float(np.min(np.minimum(q - self.controller.low, self.controller.high - q))))
            prev_q = q
            snapshot = self._physical_snapshot()
            center, lowest, rotation, corners = snapshot
            tracker.update(
                float(self.data.time), center[:2], corners[:, :2], lowest - self.surface_z_m,
                bilateral=min(contacts["fixed_n"], contacts["moving_n"]) >= threshold,
                floor_supported=contacts["floor_n"] >= threshold,
                robot_contact=contacts["robot_cube_contact"],
                open_reached=q[-1] >= success_config["release_actual_rad"],
                upright=rotation[2, 2] >= upright_cos,
            )
            if not tracker.terminated and not tracker.truncated and not deadline:
                half = self.cube_side_length_m / 2
                if center[2] < self.surface_z_m - self._drop_margin_m:
                    self._failure = "cube_fallen"
                elif np.any(center[:2] < self._board[:, 0] - half) or np.any(center[:2] > self._board[:, 1] + half):
                    self._failure = "cube_out_of_board"
            if deadline or tracker.terminated or tracker.truncated or self._failure:
                break
        timeout = tracker.truncated or (deadline and not tracker.terminated)
        tracker.truncated = timeout
        _, info = self._state(end_reason="success" if tracker.terminated else "time_limit" if timeout else self._failure)
        observe = self._observe()
        after = self._reward_state(snapshot, contacts)
        reward, terms = self.reward_function.evaluate(
            before, after, elapsed_s=float(self.data.time) - start_time, success=tracker.terminated,
            failure=bool(self._failure), timeout=timeout, interference=interference,
        )
        tcp = self.robot.eef_position()
        tcp_rotation = self.robot.eef_rotation()
        info.update(
            command=asdict(command),
            robot_qpos_rad=q,
            tcp_xyz_m=tcp,
            max_substep_joint_delta_rad=max_substep_joint_delta,
            min_joint_margin_rad=min_margin,
            interference=tuple(sorted(interference)),
            touched_cube=touched_cube,
            cube_jaw_geoms=tuple(sorted(jaw_geoms)),
            is_success=tracker.terminated,
            is_failure=bool(self._failure),
            grasped=tracker.grasped, lifted=tracker.lifted, carried=tracker.carried, placed=tracker.placed,
            held_s=tracker.held_s, reward_mode=self.reward_function.mode, reward_terms=terms,
            placement=dict(
                cube_center_m=center, cube_lowest_m=lowest, cube_relative_tcp_m=tcp_rotation.T @ (center - tcp),
                fixed_n=contacts["fixed_n"], moving_n=contacts["moving_n"], floor_n=contacts["floor_n"],
                inside=tracker.inside, robot_contact=contacts["robot_cube_contact"],
            ),
        )
        return observe, reward, tracker.terminated or bool(self._failure), timeout, info
