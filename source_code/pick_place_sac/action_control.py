"""Task-independent continuous action mapping for the six position actuators."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import yaml

from .env import ROBOT_JOINTS


DEFAULT_POLICY_CONFIG = Path(__file__).resolve().parents[1] / "policy_control.yaml"


@dataclass(frozen=True)
class Command:
    targets_rad: np.ndarray
    requested_xyz_m: np.ndarray
    solved_xyz_m: np.ndarray | None
    ik_residual_m: float
    accepted: bool
    motion_scale: float
    reason: str


class ActionController:
    """Inputs are a policy action, robot feedback and bounds. No task state is needed."""

    def __init__(self, robot, action_dim, config_path=None):
        if action_dim not in (5, 6):
            raise ValueError("Action dimension must be 5 or 6")
        self.robot = robot
        self.action_dim = action_dim
        with Path(config_path or DEFAULT_POLICY_CONFIG).open(encoding="utf-8") as stream:
            self.config = yaml.safe_load(stream)
        model = robot.model
        self.actuators = [model.actuator(name).id for name in ROBOT_JOINTS]
        self.joints = [model.joint(name).id for name in ROBOT_JOINTS]
        self.qpos_index = model.jnt_qposadr[self.joints]
        self.qvel_index = model.jnt_dofadr[self.joints]
        joint_ranges = model.jnt_range[self.joints]
        actuator_ranges = model.actuator_ctrlrange[self.actuators]
        user_ranges = np.asarray([self.config["joint_limits_rad"][name] for name in ROBOT_JOINTS], dtype=float)
        if user_ranges.shape != (len(ROBOT_JOINTS), 2):
            raise ValueError("Each configured joint needs two limits")
        self.low = np.maximum.reduce((user_ranges[:, 0], joint_ranges[:, 0], actuator_ranges[:, 0]))
        self.high = np.minimum.reduce((user_ranges[:, 1], joint_ranges[:, 1], actuator_ranges[:, 1]))
        self.gripper_range = np.asarray(self.config["gripper_target_rad"], dtype=float)
        self.workspace = np.asarray(self.config["tcp_workspace_m"], dtype=float)
        self.xyz_scale = np.asarray(self.config["xyz_step_m"], dtype=float)
        self.ik = self.config["ik"]
        self.flex = self.config["five_dim"]
        self.max_step = np.array([
            *([self.config["arm_step_rad"]] * 3),
            self.config["flex_step_rad"], self.config["roll_step_rad"], self.config["gripper_step_rad"],
        ])
        if (
            self.gripper_range.shape != (2,) or self.xyz_scale.shape != (3,)
            or not np.all(np.isfinite([*self.low, *self.high, *self.gripper_range, *self.xyz_scale]))
            or not np.all(self.low < self.high)
            or not self.low[-1] <= self.gripper_range[0] < self.gripper_range[1] <= self.high[-1]
            or not np.all(self.xyz_scale > 0)
            or self.workspace.shape != (3, 2) or not np.isfinite(self.workspace).all()
            or not np.all(self.workspace[:, 0] < self.workspace[:, 1])
            or not np.all(np.isfinite(self.max_step) & (self.max_step > 0))
            or self.ik["iterations"] < 1 or self.flex["flex_candidates"] < 2
            or not 0 < self.ik["solver_tolerance_m"] <= self.ik["accepted_residual_m"]
            or not self.ik["damping"] > 0
            or not self.ik["backtrack"] or not all(0 < scale <= 1 for scale in self.ik["backtrack"])
        ):
            raise ValueError("Invalid policy controller bounds or scales")
        # Base of the XYZ increment: "measured" (default, every policy up to sensor36_v11g_sac): the measured TCP;
        # "command": the TCP of the last applied joint target (FK), so a joint that settles short of its target
        # (real shoulder_lift ~0.09 rad, 12/19) leaves a fixed offset the policy can correct instead of a creep.
        self.xyz_reference = self.config.get("xyz_reference", "measured")
        if self.xyz_reference not in ("measured", "command"):
            raise ValueError("xyz_reference must be 'measured' or 'command'")

    def joint_positions(self):
        return self.robot.data.qpos[self.qpos_index].copy()

    def command_tcp(self, targets=None):
        """TCP (base frame) of the arm and wrist at a joint target (default: the applied one), by FK."""
        data, model = self.robot.data, self.robot.model
        targets = data.ctrl[self.actuators] if targets is None else np.asarray(targets, dtype=float)
        index = self.qpos_index[:5]
        saved = data.qpos[index].copy()
        data.qpos[index] = targets[:5]
        mujoco.mj_kinematics(model, data)
        try:
            return np.asarray(self.robot.eef_position(), dtype=float).copy()
        finally:
            data.qpos[index] = saved
            mujoco.mj_kinematics(model, data)

    def reference_xyz(self):
        """Base point of the XYZ action (see xyz_reference)."""
        return self.command_tcp() if self.xyz_reference == "command" else self.robot.eef_position()

    def scale_for_period(self, period_s):
        """Use the same rate caps in SI units for each experimental action period."""
        reference = self.config.get("timing", {}).get("rate_reference_period_s")
        if reference is not None:
            if not np.isfinite(reference) or reference <= 0:
                raise ValueError("rate_reference_period_s must be positive")
            self.xyz_scale *= period_s / reference
            self.max_step *= period_s / reference

    def validate(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (self.action_dim,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError(f"Expected {self.action_dim} finite action values in [-1, 1]")
        return action

    def solve_pose(self, xyz, roll, flex=None, *, prior=None, limit_step=True):
        """Find a robot pose for a TCP command, optionally fixing the flex joint."""
        prior = self.robot.data.ctrl[self.actuators] if prior is None else np.asarray(prior)
        low, high = self.low.copy(), self.high.copy()
        if limit_step:
            low, high = np.maximum(low, prior - self.max_step), np.minimum(high, prior + self.max_step)
        if not low[4] <= roll <= high[4] or (flex is not None and not low[3] <= flex <= high[3]):
            return None, float("inf"), None
        flexes = [flex] if flex is not None else np.unique(np.r_[
            np.linspace(low[3], high[3], self.flex["flex_candidates"]), np.clip(prior[3], low[3], high[3]),
        ])
        best = None
        min_residual = float("inf")
        for angle in flexes:
            joints, residual, rotation = self.robot.solve_position_ik(
                xyz, (angle, roll), arm_seed=prior[:3], arm_limits=np.column_stack((low[:3], high[:3])),
                iterations=self.ik["iterations"], damping=self.ik["damping"], tolerance_m=self.ik["solver_tolerance_m"],
            )
            min_residual = min(min_residual, residual)
            if residual > self.ik["accepted_residual_m"]:
                continue
            tilt = np.arccos(np.clip(-rotation[2, 0], -1, 1))
            motion = np.linalg.norm(np.r_[joints, angle] - prior[:4])
            cost = abs(tilt - np.deg2rad(self.flex["preferred_tilt_from_down_deg"])) + self.flex["continuity_weight"] * motion
            if best is None or cost < best[0]:
                best = (cost, np.r_[joints, angle, roll], residual, rotation)
        if best is None:
            return None, min_residual, None
        return best[1:]

    def apply(self, action):
        action = self.validate(action)
        data = self.robot.data
        prior = data.ctrl[self.actuators].copy()
        measured_xyz = self.reference_xyz()          # name kept: the measured TCP unless xyz_reference=command
        requested_xyz = measured_xyz + action[:3] * self.xyz_scale
        bounded = np.clip(requested_xyz, self.workspace[:, 0], self.workspace[:, 1])
        wrist_delta = action[3] * self.max_step[4]
        flex_delta = action[4] * self.max_step[3] if self.action_dim == 6 else None
        # The gripper receives its requested target even when the arm IK is rejected.
        grip = float(np.interp(action[-1], (-1, 1), self.gripper_range))
        grip = np.clip(grip, prior[-1] - self.max_step[-1], prior[-1] + self.max_step[-1])
        grip = np.clip(grip, self.low[-1], self.high[-1])
        targets = prior.copy()
        targets[-1] = grip
        min_residual = float("inf")
        for scale in self.ik["backtrack"]:
            xyz = np.clip(measured_xyz + scale * (bounded - measured_xyz), self.workspace[:, 0], self.workspace[:, 1])
            roll = np.clip(prior[4] + scale * wrist_delta, self.low[4], self.high[4])
            flex = None if flex_delta is None else np.clip(prior[3] + scale * flex_delta, self.low[3], self.high[3])
            pose, residual, _ = self.solve_pose(xyz, roll, flex, prior=prior)
            min_residual = min(min_residual, residual)
            if pose is not None:
                targets[:5] = pose
                data.ctrl[self.actuators] = targets
                limited = scale < 1 or np.any(requested_xyz != bounded) or roll != prior[4] + scale * wrist_delta
                limited |= flex is not None and flex != prior[3] + scale * flex_delta
                return Command(targets, requested_xyz, xyz, residual, True, scale, "limited" if limited else "")
        data.ctrl[self.actuators] = targets
        return Command(targets, requested_xyz, None, min_residual, False, 0.0, "ik_rejected")
