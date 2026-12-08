"""Record raw Jetson joint and TCP feedback as JSON Lines."""

import argparse
from collections import deque
import json
import math
import sys
import time


JOINT_TOPIC = "/real/joint_states"
POSE_TOPIC = "/ee_pose"
APPLIED_TARGET_TOPIC = "/robot/applied_joint_targets"
MAX_TARGET_AGE_NS = 250_000_000
JOINT_NAMES = (
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
)


def ordered_values(names, values):
    if len(names) != len(values) or len(set(names)) != len(names):
        return None
    by_name = dict(zip(names, values))
    if any(name not in by_name or not math.isfinite(by_name[name]) for name in JOINT_NAMES):
        return None
    return [by_name[name] for name in JOINT_NAMES]


def header_stamp_ns(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


class AppliedTargetHistory:
    """Associate the latest known driver setpoint with an earlier joint sample."""

    def __init__(self):
        self._recent = deque(maxlen=32)

    def add(self, message):
        stamp = header_stamp_ns(message)
        if stamp > 0:
            positions = ordered_values(message.name, message.position)
            # Empty or malformed positions supersede an older setpoint.
            self._recent.append((stamp, positions))

    def at(self, sample_stamp):
        eligible = (
            (stamp, positions) for stamp, positions in reversed(self._recent)
            if 0 <= sample_stamp - stamp <= MAX_TARGET_AGE_NS
        )
        stamp, positions = max(
            eligible, key=lambda item: (item[0], item[1] is None), default=(None, None)
        )
        return (positions, stamp) if positions is not None else (None, None)


def joint_fields(message, targets=None):
    positions, stamp = (None, None) if targets is None else targets.at(header_stamp_ns(message))
    return {
        "joint_names": JOINT_NAMES,
        "joint_position_rad": ordered_values(message.name, message.position),
        "joint_velocity_rad_s": ordered_values(message.name, message.velocity),
        "joint_effort": ordered_values(message.name, message.effort),
        "last_applied_target_rad": positions,
        "last_applied_target_stamp_ns": stamp,
    }


def joint_message_record(message, topic, received_ns):
    """Normalize named JointState vectors and retain their source and receive times."""
    fields = joint_fields(message)
    fields.pop("last_applied_target_rad")
    fields.pop("last_applied_target_stamp_ns")
    return dict(topic=topic, source_stamp_ns=header_stamp_ns(message), received_ros_ns=received_ns, **fields)


def pose_fields(message):
    p = message.pose.position
    q = message.pose.orientation
    xyz = [p.x, p.y, p.z]
    quaternion = [q.x, q.y, q.z, q.w]
    valid = (
        message.header.frame_id == "base_link"
        and all(math.isfinite(value) for value in xyz + quaternion)
        and math.isclose(math.hypot(*quaternion), 1.0, abs_tol=1e-3)
    )
    return {
        "tcp_xyz_m": xyz if valid else None,
        "tcp_quaternion_xyzw": quaternion if valid else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=5.0, help="Recording duration in seconds")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be a finite positive number")

    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import JointState

    rclpy.init(args=[])
    node = rclpy.create_node("term_robot_feedback_recorder")
    qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT)
    target_qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
    targets = AppliedTargetHistory()
    received = set()

    def emit(topic, message, extract):
        received_at_ns = time.monotonic_ns()
        header = message.header
        record = {
            "topic": topic,
            "frame_id": header.frame_id,
            "source_stamp_ns": header_stamp_ns(message),
            "received_ros_ns": node.get_clock().now().nanoseconds,
            "received_monotonic_ns": received_at_ns,
            **extract(message),
        }
        print(json.dumps(record, allow_nan=False), flush=True)
        received.add(topic)

    try:
        node.create_subscription(JointState, APPLIED_TARGET_TOPIC, targets.add, target_qos)
        node.create_subscription(
            JointState, JOINT_TOPIC, lambda msg: emit(
                JOINT_TOPIC, msg, lambda sample: joint_fields(sample, targets)
            ), qos
        )
        node.create_subscription(
            PoseStamped, POSE_TOPIC, lambda msg: emit(POSE_TOPIC, msg, pose_fields), qos
        )
        deadline = time.monotonic() + args.duration
        while rclpy.ok() and (remaining := deadline - time.monotonic()) > 0:
            rclpy.spin_once(node, timeout_sec=min(remaining, 0.2))
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    missing = {JOINT_TOPIC, POSE_TOPIC} - received
    if missing:
        print("No samples received: " + ", ".join(sorted(missing)), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
