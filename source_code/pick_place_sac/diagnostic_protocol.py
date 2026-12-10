"""Shared limits and ROS interface for one empty-hand diagnostic movement."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import yaml

from .action_mapping import action_steps
from .real_robot_ik import DRIVER_SPEED_LIMITS_RAD_S, tcp_pose
from .record_robot_feedback import JOINT_NAMES


TARGET_TOPIC = "/robot/diagnostic_joint_targets"
HEARTBEAT_TOPIC = "/robot/diagnostic_heartbeat"
STATUS_TOPIC = "/robot/diagnostic_status"
DRIVER_NAME = "arm_io"
DEFAULT_CONTROL = Path(__file__).resolve().parents[1] / "policies/sensor36_final/policy_control.yaml"
PERIOD_S = .04
STEP_RAD = .008
ENTRY_X_MIN_M = .15  # Week12 simulated EEF lower X; field clearance is required separately.
WRIST_ROLL_STEP_MAX_RAD = .032
WRIST_ROLL_INDEX = JOINT_NAMES.index("wrist_roll")
SPEED_RAD_S = .10
TRACK_TOL_RAD = .004
READY_LEAD_RAD = STEP_RAD + TRACK_TOL_RAD  # Previous settled error plus one diagnostic step.
ACK_TOL_RAD = .002
ARM_TIMEOUT_S = 20.
POLICY_TRIAL_S = 30.  # Official pick-and-place trial duration.
COMMAND_TIMEOUT_S = .75
HEARTBEAT_PERIOD_S = .05
HEARTBEAT_TIMEOUT_S = .25
FEEDBACK_TIMEOUT_S = .20
TICKET_TIMEOUT_S = .20


@dataclass(frozen=True)
class Profile:
    control: dict
    low: np.ndarray
    high: np.ndarray
    workspace: np.ndarray
    digest: str

    @classmethod
    def load(cls, path):
        control = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        limits = np.asarray([control["joint_limits_rad"][name] for name in JOINT_NAMES], dtype=float)
        workspace = np.asarray(control["tcp_workspace_m"], dtype=float)
        gripper = np.asarray(control["gripper_target_rad"], dtype=float)
        if (workspace.shape != (3, 2) or limits.shape != (6, 2) or gripper.shape != (2,)
                or not np.isfinite(workspace).all() or not np.isfinite(limits).all()
                or np.any(limits[:, 0] >= limits[:, 1]) or np.any(workspace[:, 0] >= workspace[:, 1])
                or not limits[-1, 0] <= gripper[0] < gripper[1] <= limits[-1, 1]):
            raise ValueError("Invalid diagnostic joint, workspace or gripper limits")
        digest = sha256(json.dumps(control, sort_keys=True, allow_nan=False).encode()).hexdigest()
        return cls(control, limits[:, 0], limits[:, 1], workspace, digest)


def validate_pose(joints, profile, *, entry_x_min=None):
    joints = np.asarray(joints, dtype=float)
    if joints.shape != (6,) or not np.isfinite(joints).all():
        raise ValueError("invalid_joint_vector")
    if np.any(joints < profile.low) or np.any(joints > profile.high):
        raise ValueError("diagnostic_joint_limit")
    tcp, _ = tcp_pose(joints)
    bounds = profile.workspace.copy()
    if entry_x_min is not None:
        bounds[0, 0] = entry_x_min
    if np.any(tcp < bounds[:, 0]) or np.any(tcp > bounds[:, 1]):
        raise ValueError(f"diagnostic_tcp_workspace: tcp_m={tcp.round(6).tolist()}, "
                         f"bounds_m={bounds.tolist()}")
    return tcp


def validate_entry_goal(goal, measured, applied, profile):
    """Allow only a small inward motion of one arm joint, with wrist and jaw held."""
    measured_tcp = validate_pose(measured, profile, entry_x_min=ENTRY_X_MIN_M)
    start = validate_pose(applied, profile, entry_x_min=ENTRY_X_MIN_M)
    if measured_tcp[0] >= profile.workspace[0, 0]:
        raise ValueError("workspace_entry_already_inside")
    if np.max(np.abs(np.asarray(measured) - applied)) > TRACK_TOL_RAD:
        raise ValueError("robot_not_at_applied_target")
    delta = np.asarray(goal) - applied
    if (np.count_nonzero(np.abs(delta) > 1e-10) != 1 or np.any(np.abs(delta[3:]) > 1e-10)
            or np.max(np.abs(delta)) > STEP_RAD + 1e-10):
        raise ValueError("workspace_entry_joint_step")
    end = validate_pose(goal, profile, entry_x_min=start[0])
    if end[0] <= max(start[0], measured_tcp[0]) + 1e-10:
        raise ValueError("workspace_entry_not_inward")
    middle = validate_pose(np.asarray(applied) + .5 * delta, profile, entry_x_min=start[0])
    if min(middle[2], end[2]) < start[2] - 1e-10:
        raise ValueError("workspace_entry_descends")
    return end


def target_errors(goal, measured, applied):
    """Check requested-to-written and measured-to-written errors separately."""
    applied = np.asarray(applied, dtype=float)
    return np.abs(np.asarray(goal) - applied), np.abs(np.asarray(measured) - applied)


def validate_goal(goal, measured, applied, profile, *, ready_pose=False):
    """Check the complete target against the same limits on PC and Jetson."""
    goal, measured, applied = [np.asarray(value, dtype=float) for value in (goal, measured, applied)]
    for joints in (goal, measured, applied):
        validate_pose(joints, profile)
    if ready_pose:
        if np.max(np.abs(goal - measured)) > READY_LEAD_RAD + 1e-10:
            raise ValueError("ready_pose_target_lead_limit")
    elif np.max(np.abs(measured - applied)) > TRACK_TOL_RAD:
        raise ValueError("robot_not_at_applied_target")
    delta = np.abs(goal - applied)
    other_axes = np.arange(len(JOINT_NAMES)) != WRIST_ROLL_INDEX
    roll_only = np.all(delta[other_axes] <= 1e-10)
    step_limit = WRIST_ROLL_STEP_MAX_RAD if roll_only and not ready_pose else STEP_RAD
    if np.max(delta) > step_limit + 1e-10:
        raise ValueError("diagnostic_step_limit")
    grip_low, grip_high = profile.control["gripper_target_rad"]
    if not min(grip_low, applied[-1]) <= goal[-1] <= max(grip_high, applied[-1]):
        raise ValueError("diagnostic_gripper_limit")
    validate_pose((measured + goal) * .5, profile)


def validate_policy_goal(goal, measured, applied, profile, *, arm_lead=None):
    goal, measured, applied = [np.asarray(value, dtype=float) for value in (goal, measured, applied)]
    for joints in (goal, measured, applied, (measured + goal) * .5, (applied + goal) * .5):
        validate_pose(joints, profile)
    _, steps = action_steps(profile.control, PERIOD_S)
    delta = np.abs(goal - applied)
    maximum = np.minimum(steps, DRIVER_SPEED_LIMITS_RAD_S * PERIOD_S)
    if arm_lead is not None:
        delta[:3] = np.abs(goal[:3] - measured[:3])
        maximum[:3] = np.minimum(steps[:3], arm_lead)
    if np.any(delta > maximum + 1e-10):
        raise ValueError("policy_step_limit")
    grip_low, grip_high = profile.control["gripper_target_rad"]
    if not min(grip_low, applied[-1]) <= goal[-1] <= max(grip_high, applied[-1]):
        raise ValueError("policy_gripper_limit")
