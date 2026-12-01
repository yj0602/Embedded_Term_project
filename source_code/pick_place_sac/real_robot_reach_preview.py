"""Plan the term-project empty-gripper approach without publishing commands."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import yaml

from .real_robot_feedback import fresh, read_jsonl, vector
from .real_robot_ik import DRIVER_SPEED_LIMITS_RAD_S, solve_position, tcp_kinematics
from .record_robot_feedback import JOINT_NAMES, JOINT_TOPIC


CONFIG_DIR = Path(__file__).resolve().parents[1]
MAX_TCP_STEP_M = 0.003
PREVIEW_PERIOD_S = 0.17


def latest_joints(records):
    sample = None
    for record in records:
        if record.get("topic") == JOINT_TOPIC:
            sample = record
    if sample is None or not fresh(sample, 0.20) or sample.get("joint_names") != list(JOINT_NAMES):
        raise ValueError("Latest recorded joint sample is missing, stale or has an unexpected order")
    q = vector(sample.get("joint_position_rad"), len(JOINT_NAMES))
    if q is None:
        raise ValueError("Latest sample needs six valid measured joint positions")
    return q


def closest_pose(point, previous, limits, workspace, ik):
    low, high = limits
    step = DRIVER_SPEED_LIMITS_RAD_S * PREVIEW_PERIOD_S
    low = np.maximum(low, previous - step)
    high = np.minimum(high, previous + step)
    poses = []
    for flex in np.unique(np.r_[previous[3], np.linspace(low[3], high[3], 7)]):
        fixed_low, fixed_high = low.copy(), high.copy()
        fixed_low[3] = fixed_high[3] = flex
        target, solved, residual = solve_position(point, previous, fixed_low, fixed_high, ik)
        if residual <= ik["accepted_residual_m"] and np.all(
            (workspace[:, 0] <= solved) & (solved <= workspace[:, 1])
        ):
            poses.append((np.linalg.norm(target - previous), residual, target, solved))
    return min(poses, key=lambda item: (item[0], item[1])) if poses else None


def plan_route(q, start_xy, goal_xy, clearance_z_m, control):
    bounds = np.asarray([control["joint_limits_rad"][name] for name in JOINT_NAMES], dtype=float)
    workspace = np.asarray(control["tcp_workspace_m"], dtype=float)
    if np.any(q < bounds[:, 0]) or np.any(q > bounds[:, 1]):
        raise ValueError("Measured joints are outside the configured limits")
    start = tcp_kinematics(q)[0]
    above_start = np.r_[start_xy, clearance_z_m]
    above_goal = np.r_[goal_xy, clearance_z_m]
    if clearance_z_m < start[2]:
        raise ValueError("The preview clearance must not descend from the current TCP height")
    if any(np.any((point < workspace[:, 0]) | (point > workspace[:, 1]))
           for point in (start, above_start, above_goal)):
        raise ValueError("The current TCP or requested waypoint is outside the configured workspace")

    # Preserve the measured roll and gripper angle throughout this empty-arm diagnostic.
    bounds[4:, 0] = bounds[4:, 1] = q[4:]
    home_x, home_y = start[:2]
    alternatives = (None, np.array([home_x + 0.4 * (start_xy[0] - home_x), home_y, clearance_z_m]),
                    np.array([home_x + 0.5 * (start_xy[0] - home_x), home_y, clearance_z_m]))
    for via in alternatives:
        stages = [("above_start", above_start), ("above_goal", above_goal)]
        if via is not None:
            stages.insert(0, ("rise", via))
        previous = q.copy()
        xyz = start
        path = []
        complete = True
        for label, endpoint in stages:
            steps = math.ceil(np.linalg.norm(endpoint - xyz) / MAX_TCP_STEP_M)
            for fraction in np.linspace(0, 1, steps + 1)[1:]:
                desired = xyz + fraction * (endpoint - xyz)
                result = closest_pose(desired, previous, bounds.T, workspace, control["ik"])
                if result is None:
                    complete = False
                    break
                _, residual, previous, solved = result
                path.append({
                    "waypoint": label, "tcp_xyz_m": solved.tolist(), "ik_residual_m": residual,
                    "candidate_joint_target_rad": dict(zip(JOINT_NAMES, previous.tolist())),
                })
            if not complete:
                break
            xyz = endpoint
        if complete:
            return path
    raise ValueError("No approach reached both waypoints within the configured IK and step limits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clearance-z-m", type=float, required=True, help="Candidate TCP height in base_link")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--joint-rad", type=float, nargs=6, metavar="RAD", help="Six measured angles in team order")
    source.add_argument("--feedback", type=Path, help="Recorder JSONL, defaults to stdin")
    args = parser.parse_args()
    if not math.isfinite(args.clearance_z_m):
        parser.error("--clearance-z-m must be finite")
    try:
        if args.joint_rad is not None:
            joints = vector(args.joint_rad, len(JOINT_NAMES))
            if joints is None:
                raise ValueError("--joint-rad needs six finite measured angles")
        elif args.feedback:
            with args.feedback.open(encoding="utf-8") as stream:
                joints = latest_joints(read_jsonl(stream))
        else:
            joints = latest_joints(read_jsonl(sys.stdin))
        task = yaml.safe_load((CONFIG_DIR / "pick_place_config.yaml").read_text(encoding="utf-8"))
        control = yaml.safe_load((CONFIG_DIR / "policy_control.yaml").read_text(encoding="utf-8"))
        start_xy = [np.mean(task["spawn"][axis]) for axis in ("x_m", "y_m")]
        path = plan_route(joints, start_xy, task["target"]["center_xy_m"], args.clearance_z_m, control)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "hardware_output": False,
        "start_tcp_xyz_m": tcp_kinematics(joints)[0].tolist(),
        "preview_period_s": PREVIEW_PERIOD_S,
        "max_ik_residual_m": max((step["ik_residual_m"] for step in path), default=0.0),
        "path": path,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
