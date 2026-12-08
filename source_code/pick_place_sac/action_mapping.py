"""Shared policy increments, IK backtracking and joint-rate clipping."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Command:
    targets_rad: np.ndarray
    requested_xyz_m: np.ndarray
    solved_xyz_m: np.ndarray | None
    ik_residual_m: float
    accepted: bool
    motion_scale: float
    reason: str


def action_steps(config, period_s=None):
    reference = config.get("timing", {}).get("rate_reference_period_s")
    if period_s is not None and (not np.isfinite(period_s) or period_s <= 0):
        raise ValueError("Control period must be positive and finite")
    if reference is not None and (not np.isfinite(reference) or reference <= 0):
        raise ValueError("rate_reference_period_s must be positive and finite")
    factor = period_s / reference if period_s is not None and reference is not None else 1.
    return np.asarray(config["xyz_step_m"], dtype=float) * factor, np.array([
        *([config["arm_step_rad"]] * 3),
        config["flex_step_rad"], config["roll_step_rad"], config["gripper_step_rad"],
    ]) * factor


def validate_action(action, size):
    action = np.asarray(action, dtype=np.float64)
    if action.shape != (size,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
        raise ValueError(f"Expected {size} finite action values in [-1, 1]")
    return action


def rate_limited_targets(prior, requested, step, *, uniform=False):
    delta = np.asarray(requested) - np.asarray(prior)
    if uniform:
        active = np.abs(delta) > 0
        fraction = np.min(np.asarray(step)[active] / np.abs(delta[active]), initial=1.0)
        return prior + fraction * delta
    return np.clip(requested, prior - step, prior + step)


def map_action(action, measured_xyz, prior, limits, workspace, xyz_step, joint_step,
               gripper_range, backtrack, solve_pose):
    """Map a validated action using the caller's position IK implementation."""
    low, high = limits
    workspace_low, workspace_high = workspace.T
    requested = measured_xyz + action[:3] * xyz_step
    bounded = np.clip(requested, workspace_low, workspace_high)
    roll_delta = action[3] * joint_step[4]
    flex_delta = action[4] * joint_step[3] if len(action) == 6 else None
    grip = np.interp(action[-1], (-1, 1), gripper_range)
    grip = np.clip(grip, prior[-1] - joint_step[-1], prior[-1] + joint_step[-1])
    targets = prior.copy()
    targets[-1] = np.clip(grip, low[-1], high[-1])
    min_residual = float("inf")
    for scale in backtrack:
        xyz = np.clip(measured_xyz + scale * (bounded - measured_xyz), workspace_low, workspace_high)
        roll_request = prior[4] + scale * roll_delta
        flex_request = None if flex_delta is None else prior[3] + scale * flex_delta
        roll = np.clip(roll_request, low[4], high[4])
        flex = None if flex_request is None else np.clip(flex_request, low[3], high[3])
        pose, residual, _ = solve_pose(xyz, roll, flex, prior=prior)
        min_residual = min(min_residual, residual)
        if pose is not None:
            targets[:5] = pose
            limited = scale < 1 or np.any(requested != bounded) or roll != roll_request or flex != flex_request
            return Command(targets, requested, xyz, residual, True, scale, "limited" if limited else "")
    return Command(targets, requested, None, min_residual, False, 0., "ik_rejected")
