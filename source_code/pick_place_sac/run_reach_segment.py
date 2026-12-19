"""Inspect one empty-arm approach segment without sending motor goals."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml

from .real_robot_ik import DRIVER_SPEED_LIMITS_RAD_S, tcp_kinematics
from .real_robot_reach_preview import CONFIG_DIR, PREVIEW_PERIOD_S
from .record_robot_feedback import JOINT_NAMES


SEGMENTS = ("rise", "above_start", "above_goal")


def segment_targets(plan, segment, control):
    if plan.get("hardware_output") is not False or plan.get("preview_period_s") != PREVIEW_PERIOD_S:
        raise ValueError("Expected a term-project reach preview")
    path = plan["path"]
    labels = [SEGMENTS.index(item["waypoint"]) for item in path]
    if labels != sorted(labels):
        raise ValueError("Waypoints are out of order")
    targets = np.array([[item["candidate_joint_target_rad"][name] for name in JOINT_NAMES] for item in path])
    points = np.array([item["tcp_xyz_m"] for item in path])
    limits = np.asarray([control["joint_limits_rad"][name] for name in JOINT_NAMES])
    workspace = np.asarray(control["tcp_workspace_m"])
    if (
        targets.ndim != 2 or targets.shape[1] != len(JOINT_NAMES)
        or points.shape != (len(targets), 3)
        or not np.isfinite(targets).all() or not np.isfinite(points).all()
        or np.any(targets < limits[:, 0]) or np.any(targets > limits[:, 1])
        or np.any(points < workspace[:, 0]) or np.any(points > workspace[:, 1])
        or np.any(np.abs(np.diff(targets, axis=0)) > PREVIEW_PERIOD_S * DRIVER_SPEED_LIMITS_RAD_S + 1e-8)
        or np.any(targets[:, 4:] != targets[0, 4:])
    ):
        raise ValueError("Plan exceeds workspace, joint or step limits, or changes roll/gripper")
    if any(np.linalg.norm(tcp_kinematics(target)[0] - point) > 1e-6 for target, point in zip(targets, points)):
        raise ValueError("Plan TCP points do not match the joint targets")
    selected = np.array(labels) == SEGMENTS.index(segment)
    if not np.any(selected):
        raise ValueError(f"The plan has no {segment} segment")
    return targets[selected], points[selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="JSON from real_robot_reach_preview")
    parser.add_argument("--segment", choices=SEGMENTS, required=True)
    args = parser.parse_args()
    try:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        control = yaml.safe_load((CONFIG_DIR / "policy_control.yaml").read_text(encoding="utf-8"))
        targets, points = segment_targets(plan, args.segment, control)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"segment": args.segment, "waypoints": len(targets),
                      "end_tcp_xyz_m": points[-1].tolist(), "hardware_output": False}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
