"""Shared limits and ROS interface for one empty-hand diagnostic movement."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import yaml

from .real_robot_ik import tcp_pose
from .record_robot_feedback import JOINT_NAMES


TARGET_TOPIC = "/robot/diagnostic_joint_targets"
HEARTBEAT_TOPIC = "/robot/diagnostic_heartbeat"
STATUS_TOPIC = "/robot/diagnostic_status"
DRIVER_NAME = "arm_io"
DEFAULT_CONTROL = Path(__file__).resolve().parents[1] / "policies/sensor36_final/policy_control.yaml"
PERIOD_S = .04
STEP_RAD = .008
WRIST_ROLL_STEP_MAX_RAD = .032
WRIST_ROLL_INDEX = JOINT_NAMES.index("wrist_roll")
SPEED_RAD_S = .10
TRACK_TOL_RAD = .004
ACK_TOL_RAD = .002
ARM_TIMEOUT_S = 20.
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


def validate_goal(goal, measured, applied, profile):
    """Check the complete target against the same limits on PC and Jetson."""
    goal, measured, applied = [np.asarray(value, dtype=float) for value in (goal, measured, applied)]
    for joints in (goal, measured, applied):
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError("invalid_joint_vector")
        if np.any(joints < profile.low) or np.any(joints > profile.high):
            raise ValueError("diagnostic_joint_limit")
    if np.max(np.abs(measured - applied)) > TRACK_TOL_RAD:
        raise ValueError("robot_not_at_applied_target")
    delta = np.abs(goal - applied)
    other_axes = np.arange(len(JOINT_NAMES)) != WRIST_ROLL_INDEX
    roll_only = np.all(delta[other_axes] <= 1e-10)
    step_limit = WRIST_ROLL_STEP_MAX_RAD if roll_only else STEP_RAD
    if np.max(delta) > step_limit + 1e-10:
        raise ValueError("diagnostic_step_limit")
    if goal[-1] != applied[-1] and not profile.control["gripper_target_rad"][0] <= goal[-1] <= profile.control["gripper_target_rad"][1]:
        raise ValueError("diagnostic_gripper_limit")
    for fraction in (0., .5, 1.):
        tcp, _ = tcp_pose(measured + fraction * (goal - measured))
        if np.any(tcp < profile.workspace[:, 0]) or np.any(tcp > profile.workspace[:, 1]):
            raise ValueError("diagnostic_tcp_workspace")
