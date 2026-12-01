"""Preview position targets using the course robot's physical FK model."""

from dataclasses import dataclass
import math

import numpy as np


# Ordered base_link-to-gripper transforms from week7 kinematics.py.
LINK_ORIGINS = (
    ((0.0388353, -8.97657e-09, 0.0624), (3.14159, 4.18253e-17, -3.14159)),
    ((-0.0303992, -0.0182778, -0.0542), (-1.5708, -1.5708, 0.0)),
    ((-0.11257, -0.028, 1.73763e-16), (-3.63608e-16, 8.74301e-16, 1.5708)),
    ((-0.1349, 0.0052, 3.62355e-17), (4.02456e-15, 8.67362e-16, -1.5708)),
    ((5.55112e-17, -0.0611, 0.0181), (1.5708, 0.0486795, 3.14159)),
    ((-0.0079, -0.000218121, -0.0981274), (0.0, 3.14159, 0.0)),
)
# Software limits in the distributed week10 driver. Physical limits still need calibration.
DRIVER_SPEED_LIMITS_RAD_S = np.array([0.35, 0.35, 0.35, 0.45, 0.55, 0.60])


def transform_xyz_rpy(xyz, rpy):
    cr, cp, cy = (math.cos(angle) for angle in rpy)
    sr, sp, sy = (math.sin(angle) for angle in rpy)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, xyz[0]],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, xyz[1]],
        [-sp, cp * sr, cp * cr, xyz[2]],
        [0.0, 0.0, 0.0, 1.0],
    ])


FIXED_TRANSFORMS = tuple(transform_xyz_rpy(xyz, rpy) for xyz, rpy in LINK_ORIGINS)


def tcp_kinematics(joints):
    """Return TCP position, approach axis and the XYZ Jacobian for the first three joints."""
    transform = np.eye(4)
    axes, origins = [], []
    for index, fixed in enumerate(FIXED_TRANSFORMS):
        transform = transform @ fixed
        if index < 3:
            axes.append(transform[:3, 2])
            origins.append(transform[:3, 3])
        if index < 5:
            transform = transform @ transform_xyz_rpy((0.0, 0.0, 0.0), (0.0, 0.0, joints[index]))
    xyz = transform[:3, 3]
    jacobian = np.cross(axes, xyz - np.asarray(origins)).T
    return xyz, transform[:3, 0], jacobian


def solve_position(xyz, seed, low, high, settings):
    joints = np.clip(seed, low, high)
    damping = settings["damping"] ** 2 * np.eye(3)
    for _ in range(settings["iterations"]):
        position, _, jacobian = tcp_kinematics(joints)
        error = xyz - position
        if np.linalg.norm(error) <= settings["solver_tolerance_m"]:
            break
        delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping, error)
        next_joints = np.clip(joints[:3] + delta, low[:3], high[:3])
        if np.max(np.abs(next_joints - joints[:3])) < 1e-10:
            break
        joints[:3] = next_joints
    position, _, _ = tcp_kinematics(joints)
    return joints, position, float(np.linalg.norm(xyz - position))


@dataclass(frozen=True)
class TargetPreview:
    targets_rad: np.ndarray | None
    requested_tcp_xyz_m: np.ndarray
    solved_tcp_xyz_m: np.ndarray | None
    residual_m: float | None
    motion_scale: float
    reason: str


def preview_target(action, measured_xyz, previous_target, limits, config, period_s):
    """Apply the 6D contract and intersect increments with the driver speed limits."""
    a = np.asarray(action, dtype=float)
    if a.shape != (6,) or not np.isfinite(a).all() or np.any(np.abs(a) > 1):
        raise ValueError("Action must contain six finite values in [-1, 1]")
    low, high = limits
    workspace = np.asarray(config["tcp_workspace_m"])
    workspace_low, workspace_high = workspace.T
    requested = measured_xyz + a[:3] * config["xyz_step_m"]
    if np.any(measured_xyz < workspace_low) or np.any(measured_xyz > workspace_high):
        return TargetPreview(None, requested, None, None, 0.0, "tcp_outside_workspace")
    if np.any(previous_target < low) or np.any(previous_target > high):
        return TargetPreview(None, requested, None, None, 0.0, "previous_target_outside_joint_limits")

    policy_step = np.array([
        *([config["arm_step_rad"]] * 3),
        config["flex_step_rad"], config["roll_step_rad"], config["gripper_step_rad"],
    ])
    step = np.minimum(policy_step, DRIVER_SPEED_LIMITS_RAD_S * period_s)
    joint_low = np.maximum(low, previous_target - step)
    joint_high = np.minimum(high, previous_target + step)
    bounded = np.clip(requested, workspace_low, workspace_high)
    grip_request = np.interp(a[5], [-1, 1], config["gripper_target_rad"])
    grip = np.clip(grip_request, joint_low[5], joint_high[5])
    wrist_request = np.array([a[4] * config["flex_step_rad"], a[3] * config["roll_step_rad"]])
    residuals = []

    for scale in config["ik"]["backtrack"]:
        xyz = measured_xyz + scale * (bounded - measured_xyz)
        raw_wrist = previous_target[3:5] + scale * wrist_request
        seed = previous_target.copy()
        seed[3:5] = np.clip(raw_wrist, joint_low[3:5], joint_high[3:5])
        seed[5] = grip
        ik_low, ik_high = joint_low.copy(), joint_high.copy()
        ik_low[3:5] = ik_high[3:5] = seed[3:5]
        target, solved, residual = solve_position(xyz, seed, ik_low, ik_high, config["ik"])
        residuals.append(residual)
        if residual > config["ik"]["accepted_residual_m"]:
            continue
        if np.any(solved < workspace_low) or np.any(solved > workspace_high):
            continue
        limited = (
            scale < 1 or np.any(requested != bounded)
            or np.any(raw_wrist != seed[3:5]) or grip_request != grip
            or np.any(np.isclose(target[:3], joint_low[:3], rtol=0, atol=1e-8))
            or np.any(np.isclose(target[:3], joint_high[:3], rtol=0, atol=1e-8))
        )
        return TargetPreview(target, requested, solved, residual, scale, "limited" if limited else "")

    reason = (
        "solved_tcp_outside_workspace"
        if min(residuals) <= config["ik"]["accepted_residual_m"] else "ik_rejected"
    )
    return TargetPreview(None, requested, None, min(residuals), 0.0, reason)
