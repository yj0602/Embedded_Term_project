"""Replay one empty-arm approach segment through the existing ROS 2 driver."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import yaml

from .real_robot_ik import DRIVER_SPEED_LIMITS_RAD_S, tcp_kinematics
from .real_robot_reach_preview import CONFIG_DIR, PREVIEW_PERIOD_S
from .record_robot_feedback import APPLIED_TARGET_TOPIC, JOINT_NAMES, JOINT_TOPIC, header_stamp_ns, ordered_values


TARGET_TOPIC = "/joint_targets"
SEGMENTS = ("rise", "above_start", "above_goal")
FEEDBACK_TIMEOUT_S = 0.25
START_TOLERANCE_RAD = 0.025
GOAL_TOLERANCE_RAD = 0.025
TCP_TOLERANCE_M = 0.008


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


def execute_segment(targets, points):
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import JointState

    rclpy.init(args=[])
    node = rclpy.create_node("term_robot_reach_segment")
    publisher = node.create_publisher(JointState, TARGET_TOPIC, 10)
    latest = {}

    def receive(topic, message):
        values = ordered_values(message.name, message.position)
        latest[topic] = (time.monotonic(), header_stamp_ns(message), values)

    def feedback(topic, min_receive=0):
        record = latest.get(topic)
        if record is None:
            return None
        received, stamp, positions = record
        age_ns = node.get_clock().now().nanoseconds - stamp
        if (
            positions is None or stamp <= 0 or received < min_receive
            or time.monotonic() - received > FEEDBACK_TIMEOUT_S
            or not -50_000_000 <= age_ns <= 250_000_000
        ):
            return None
        return np.asarray(positions)

    try:
        sensor_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(JointState, JOINT_TOPIC, lambda msg: receive(JOINT_TOPIC, msg), sensor_qos)
        node.create_subscription(
            JointState, APPLIED_TARGET_TOPIC, lambda msg: receive(APPLIED_TARGET_TOPIC, msg), 10
        )
        until = time.monotonic() + 5
        while time.monotonic() < until and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            q, applied = feedback(JOINT_TOPIC), feedback(APPLIED_TARGET_TOPIC)
            drivers = node.get_subscriptions_info_by_topic(TARGET_TOPIC)
            if q is not None and applied is not None and [endpoint.node_name for endpoint in drivers] == ["arm_io"]:
                break
        else:
            raise RuntimeError("Expected one arm driver with fresh measured and applied targets")
        start_delta = DRIVER_SPEED_LIMITS_RAD_S * PREVIEW_PERIOD_S + START_TOLERANCE_RAD
        if (
            np.any(np.abs(targets[0] - q) > start_delta)
            or np.any(np.abs(targets[0] - applied) > start_delta)
            or np.any(np.abs(targets[0, 4:] - q[4:]) > START_TOLERANCE_RAD)
        ):
            raise RuntimeError("Current pose does not match the start of the selected segment")

        for step, (target, point) in enumerate(zip(targets, points), 1):
            if feedback(JOINT_TOPIC) is None or feedback(APPLIED_TARGET_TOPIC) is None:
                raise RuntimeError("Feedback became stale or the active setpoint was invalidated")
            message = JointState()
            message.header.stamp = node.get_clock().now().to_msg()
            message.name = list(JOINT_NAMES)
            message.position = target.tolist()
            sent = time.monotonic()
            publisher.publish(message)
            while time.monotonic() < sent + 2.0 and rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.05)
                q, applied = feedback(JOINT_TOPIC, sent), feedback(APPLIED_TARGET_TOPIC, sent)
                if q is None or applied is None or time.monotonic() < sent + PREVIEW_PERIOD_S:
                    continue
                actual = tcp_kinematics(q)[0]
                if (
                    np.max(np.abs(applied - target)) <= 0.001
                    and np.max(np.abs(q - target)) <= GOAL_TOLERANCE_RAD
                    and np.linalg.norm(actual - point) <= TCP_TOLERANCE_M
                ):
                    print(json.dumps({"step": step, "of": len(targets), "tcp_xyz_m": actual.tolist()}), flush=True)
                    break
            else:
                raise RuntimeError(f"Waypoint {step} did not settle within 2 seconds")
    except (KeyboardInterrupt, ExternalShutdownException):
        return 130
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="JSON from real_robot_reach_preview")
    parser.add_argument("--segment", choices=SEGMENTS, required=True)
    parser.add_argument("--execute", action="store_true", help="Send the selected segment on a supervised test")
    args = parser.parse_args()
    try:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        control = yaml.safe_load((CONFIG_DIR / "policy_control.yaml").read_text(encoding="utf-8"))
        targets, points = segment_targets(plan, args.segment, control)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    if args.execute:
        try:
            return execute_segment(targets, points)
        except RuntimeError as exc:
            print(f"Stopped: {exc}", file=sys.stderr)
            return 1
    print(json.dumps({"segment": args.segment, "waypoints": len(targets),
                      "end_tcp_xyz_m": points[-1].tolist(), "hardware_output": False}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
