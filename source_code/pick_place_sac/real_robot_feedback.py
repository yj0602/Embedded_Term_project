"""Align recorded JointState and TCP samples without ROS or MuJoCo."""

from bisect import bisect_left
from dataclasses import dataclass
import json

import numpy as np

from .record_robot_feedback import JOINT_NAMES, JOINT_TOPIC, POSE_TOPIC


NS_PER_SECOND = 1_000_000_000
MAX_CLOCK_LEAD_NS = 50_000_000


def read_jsonl(stream):
    for line_number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"Invalid JSON at line {line_number}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Expected an object at line {line_number}")
        yield record


def vector(value, size):
    if not isinstance(value, (list, tuple, np.ndarray)):
        return None
    try:
        values = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    return values if values.shape == (size,) and np.isfinite(values).all() else None


def positive_ns(record, field):
    value = record.get(field)
    return value if type(value) is int and value > 0 else None


def fresh(record, max_age_s):
    stamp = positive_ns(record, "source_stamp_ns")
    received = positive_ns(record, "received_ros_ns")
    return (
        stamp is not None
        and received is not None
        and -MAX_CLOCK_LEAD_NS <= received - stamp <= max_age_s * NS_PER_SECOND
    )


@dataclass(frozen=True)
class FeedbackFrame:
    stamp_ns: int | None
    received_ros_ns: int | None
    time_s: float | None
    position: np.ndarray | None
    velocity: np.ndarray | None
    velocity_source: str | None
    last_target: np.ndarray | None
    last_target_stamp_ns: int | None
    pose_stamp_ns: int | None
    tcp_xyz_m: np.ndarray | None
    quaternion_xyzw: np.ndarray | None
    issues: tuple[str, ...]


def aligned_feedback(records, *, max_age_s=0.20, max_pose_skew_s=0.025, max_gap_s=0.15):
    joints, poses = [], {}
    for record in records:
        if record.get("topic") == JOINT_TOPIC:
            joints.append(record)
        elif record.get("topic") == POSE_TOPIC and fresh(record, max_age_s):
            poses.setdefault(record["source_stamp_ns"], record)
    pose_stamps = sorted(poses)

    start_stamp = previous_stamp = previous_position = last_pose_stamp = None
    for joint in joints:
        issues = []
        stamp = positive_ns(joint, "source_stamp_ns")
        received = positive_ns(joint, "received_ros_ns")
        position = vector(joint.get("joint_position_rad"), len(JOINT_NAMES))
        names = joint.get("joint_names")
        if not isinstance(names, (list, tuple)) or tuple(names) != JOINT_NAMES or position is None:
            issues.append("invalid_joint_position_or_names")
            position = None
        if not fresh(joint, max_age_s):
            issues.append("stale_or_unsynchronized_joint_feedback")
        if stamp is not None and previous_stamp is not None and stamp <= previous_stamp:
            issues.append("non_increasing_joint_timestamp")

        velocity = vector(joint.get("joint_velocity_rad_s"), len(JOINT_NAMES))
        velocity_source = "driver" if velocity is not None else None
        if not issues:
            if start_stamp is None:
                start_stamp = stamp
            if previous_stamp is not None:
                elapsed = (stamp - previous_stamp) / NS_PER_SECOND
                if elapsed > max_gap_s:
                    issues.append("joint_feedback_gap")
                elif velocity is None and elapsed >= 0.005:
                    velocity = (position - previous_position) / elapsed
                    velocity_source = "position_difference"
            previous_stamp, previous_position = stamp, position
        if velocity is None:
            issues.append("joint_velocity_unavailable")

        last_target = vector(joint.get("last_applied_target_rad"), len(JOINT_NAMES))
        target_stamp = positive_ns(joint, "last_applied_target_stamp_ns")
        if target_stamp is None or stamp is None or target_stamp > stamp:
            last_target, target_stamp = None, None

        pose_stamp = None
        xyz = quaternion = None
        if stamp is not None and received is not None:
            index = bisect_left(pose_stamps, stamp)
            candidates = pose_stamps[max(0, index - 1):index + 1]
            candidates = [
                value for value in candidates
                if (last_pose_stamp is None or value > last_pose_stamp)
                and abs(value - stamp) <= max_pose_skew_s * NS_PER_SECOND
                and abs(poses[value]["received_ros_ns"] - received) <= max_age_s * NS_PER_SECOND
            ]
            if candidates:
                pose_stamp = min(candidates, key=lambda value: abs(value - stamp))
                pose = poses[pose_stamp]
                if pose.get("frame_id") == "base_link":
                    xyz = vector(pose.get("tcp_xyz_m"), 3)
                    quaternion = vector(pose.get("tcp_quaternion_xyzw"), 4)
                if xyz is not None and quaternion is not None and np.isclose(
                    np.linalg.norm(quaternion), 1.0, rtol=0.0, atol=1e-3
                ):
                    last_pose_stamp = pose_stamp
                else:
                    xyz = quaternion = None
        if xyz is None:
            issues.append("tcp_feedback_missing_or_unsynchronized")

        time_s = None if stamp is None or start_stamp is None else (stamp - start_stamp) / NS_PER_SECOND
        yield FeedbackFrame(
            stamp, received, time_s, position, velocity, velocity_source, last_target,
            target_stamp, pose_stamp, xyz, quaternion, tuple(issues)
        )
