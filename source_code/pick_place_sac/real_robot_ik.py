"""Preview position targets using the course robot's physical FK model."""

from dataclasses import dataclass
import math

import numpy as np

from .action_mapping import action_steps, map_action, rate_limited_targets, validate_action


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
# One Week9 encoder interval plus one interpolation interval, before encoder rounding.
ARM_TARGET_LEAD_RAD = DRIVER_SPEED_LIMITS_RAD_S[:3] * (1. / 20. + 1. / 30.)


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


def _tcp_kinematics(joints):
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
    return xyz, transform[:3, :3], jacobian


def tcp_kinematics(joints):
    """Return TCP position, the course FK x-axis and the XYZ Jacobian."""
    xyz, rotation, jacobian = _tcp_kinematics(joints)
    return xyz, rotation[:, 0], jacobian


def tcp_pose(joints):
    """Return the TCP position and the course FK orientation in base_link."""
    xyz, rotation, _ = _tcp_kinematics(joints)
    return xyz, rotation


def policy_interpolation(prior, goal, max_step):
    """Keep the trained rate clipping unless it reverses the commanded TCP motion."""
    limited = rate_limited_targets(prior, goal, max_step)
    if np.array_equal(limited[:5], goal[:5]):
        return limited
    start = tcp_pose(prior)[0]
    direction = tcp_pose(goal)[0] - start
    if (tcp_pose(limited)[0] - start) @ direction < 0.:
        # The arm and wrist jointly set TCP position. The jaw can move independently.
        limited[:5] = rate_limited_targets(prior[:5], goal[:5], max_step[:5], uniform=True)
        if (tcp_pose(limited)[0] - start) @ direction < 0.:
            limited[:5] = prior[:5]
    return limited


def solve_position(xyz, seed, low, high, settings, *, max_delta=None):
    joints = np.clip(seed, low, high)
    damping = settings["damping"] ** 2 * np.eye(3)
    for _ in range(settings["iterations"]):
        position, _, jacobian = tcp_kinematics(joints)
        error = xyz - position
        if np.linalg.norm(error) <= settings["solver_tolerance_m"]:
            break
        delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping, error)
        if max_delta is not None:
            delta = np.clip(delta, -max_delta, max_delta)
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


def tcp_in_workspace(xyz, workspace, *, check_min_z=True):
    """Check TCP bounds, with the lower Z check delegable to the measured worktable."""
    lower, upper = workspace.T
    axes = slice(None) if check_min_z else slice(2)
    return np.all(xyz[axes] >= lower[axes]) and np.all(xyz <= upper)


def preview_target(action, measured_xyz, previous_target, limits, config, period_s, *,
                   uniform_rate_limit=False, measured_joints=None, driver_rate_limit=True,
                   hold_on_ik_rejection=False, check_min_z=True):
    """Apply the 6D mapping. An online Week9 controller applies its own speed limit."""
    action = validate_action(action, 6)
    measured_xyz = np.asarray(measured_xyz, dtype=float)
    previous_target = np.asarray(previous_target, dtype=float)
    if (measured_xyz.shape != (3,) or previous_target.shape != (6,)
            or not np.isfinite(measured_xyz).all() or not np.isfinite(previous_target).all()):
        raise ValueError("Expected finite TCP and previous target vectors of lengths 3 and 6")
    if config.get("xyz_reference") == "command":
        measured_xyz = tcp_pose(previous_target)[0]
    low, high = limits
    workspace = np.asarray(config["tcp_workspace_m"], dtype=float)
    xyz_step, joint_step = action_steps(config, period_s)
    requested = measured_xyz + action[:3] * xyz_step
    if not tcp_in_workspace(measured_xyz, workspace, check_min_z=check_min_z):
        return TargetPreview(None, requested, None, None, 0., "tcp_outside_workspace")
    if np.any(previous_target < low) or np.any(previous_target > high):
        return TargetPreview(None, requested, None, None, 0., "previous_target_outside_joint_limits")

    reference = previous_target
    if measured_joints is not None:
        measured_joints = np.asarray(measured_joints, dtype=float)
        if measured_joints.shape != (6,) or not np.isfinite(measured_joints).all():
            raise ValueError("Expected six finite measured joints")
        # Arm and wrist actions are incremental. The jaw action is an absolute opening.
        reference = np.r_[measured_joints[:5], previous_target[-1]]
        if np.any(reference < low) or np.any(reference > high):
            return TargetPreview(None, requested, None, None, 0., "measured_joint_outside_limits")

    joint_low = np.maximum(low, reference - joint_step)
    joint_high = np.minimum(high, reference + joint_step)
    ik = config["ik"]
    single_wrist = measured_joints is not None and not np.any(action[:3]) and np.count_nonzero(action[3:5]) == 1
    guard_x = measured_joints is not None and action[0] != 0. and not np.any(action[1:5])
    x_direction_rejected = False
    step = np.minimum(joint_step, DRIVER_SPEED_LIMITS_RAD_S * period_s)

    def limit_targets(target):
        if not driver_rate_limit:
            return target
        limited = rate_limited_targets(previous_target, target, step, uniform=uniform_rate_limit)
        if measured_joints is not None and np.any(action[:3]):
            # Preserve the coupled IK direction. Week9 limits the actual speed of this move.
            limited[:3] = rate_limited_targets(reference[:3], target[:3],
                                               np.minimum(joint_step[:3], ARM_TARGET_LEAD_RAD), uniform=True)
        return limited

    def solve_pose(xyz, roll, flex, *, prior):
        nonlocal x_direction_rejected
        if guard_x and driver_rate_limit:
            # Solve with the wrist pose that the command's speed limit can actually reach.
            flex, roll = rate_limited_targets(previous_target[3:5], [flex, roll], step[3:5])
        if not (joint_low[3] <= flex <= joint_high[3] and joint_low[4] <= roll <= joint_high[4]):
            return None, float("inf"), None
        seed = np.r_[prior[:3], flex, roll, prior[-1]]
        if single_wrist:
            # An isolated wrist action lets the TCP move with the wrist.
            return seed[:5], float("inf"), None
        target, _, residual = solve_position(xyz, seed, joint_low, joint_high, ik, max_delta=.12)
        pose = target[:5] if residual <= ik["accepted_residual_m"] else None
        if guard_x and pose is not None:
            limited = limit_targets(target)
            if (tcp_kinematics(limited)[0][0] - measured_xyz[0]) * action[0] <= 0.:
                # Let the existing IK backtracking try a smaller Cartesian request.
                x_direction_rejected = True
                return None, residual, None
        return pose, residual, None

    command = map_action(action, measured_xyz, reference, limits, workspace, xyz_step, joint_step,
                         config["gripper_target_rad"], ik["backtrack"], solve_pose)
    residual = command.ik_residual_m if np.isfinite(command.ik_residual_m) else None
    if not command.accepted:
        reason = "x_direction_not_preserved" if x_direction_rejected else command.reason
        if hold_on_ik_rejection:
            targets = limit_targets(command.targets_rad)
            return TargetPreview(targets, requested, tcp_pose(targets)[0], residual, 0., reason)
        return TargetPreview(None, requested, None, residual, 0., reason)
    targets = limit_targets(command.targets_rad)
    solved = tcp_kinematics(targets)[0]
    if not tcp_in_workspace(solved, workspace, check_min_z=check_min_z):
        return TargetPreview(None, requested, None, residual, command.motion_scale, "solved_tcp_outside_workspace")
    reason = "limited" if np.any(targets != command.targets_rad) else command.reason
    return TargetPreview(targets, requested, solved, residual, command.motion_scale, reason)
