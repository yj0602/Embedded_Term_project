"""Preview or explicitly send one bounded, policy-free Action diagnostic."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np

from .action_mapping import action_steps, rate_limited_targets, validate_action
from .diagnostic_protocol import (
    ACK_TOL_RAD, COMMAND_TIMEOUT_S, DEFAULT_CONTROL, DRIVER_NAME, FEEDBACK_TIMEOUT_S, HEARTBEAT_PERIOD_S,
    HEARTBEAT_TOPIC, PERIOD_S, STATUS_TOPIC, STEP_RAD, TARGET_TOPIC, TRACK_TOL_RAD, Profile,
    stamp_is_fresh, validate_goal,
)
from .real_robot_ik import preview_target, tcp_pose
from .record_robot_feedback import APPLIED_TARGET_TOPIC, JOINT_NAMES, JOINT_TOPIC, joint_message_record


DISCOVERY_TIMEOUT_S = 8.
STOP_CONFIRM_S = 1.


def plan_action(kind, values, measured, prior, profile):
    measured, prior = np.asarray(measured, dtype=float), np.asarray(prior, dtype=float)
    validate_goal(prior, measured, prior, profile)
    gripper_range = profile.control["gripper_target_rad"]
    action = np.zeros(6)
    action[5] = np.interp(prior[5], gripper_range, [-1., 1.])
    if kind == "action":
        action = values
    elif kind == "xyz":
        action[:3] = values
    elif kind == "roll":
        action[3] = values
    elif kind == "flex":
        action[4] = values
    else:
        action[5] = 1. if values == "open" else -1.
    action = validate_action(action, 6)
    xyz, _ = tcp_pose(measured)
    goal = prior.copy()
    requested_tcp, residual, motion_scale = None, None, None
    if kind in ("action", "xyz"):
        preview = preview_target(action, xyz, prior, (profile.low, profile.high), profile.control, PERIOD_S,
                                 uniform_rate_limit=kind == "xyz")
        if preview.targets_rad is None:
            raise ValueError(preview.reason)
        goal[:3] = preview.targets_rad[:3]
        if kind == "action":
            goal[3:] = preview.targets_rad[3:]
        requested_tcp, residual, motion_scale = preview.requested_tcp_xyz_m.tolist(), preview.residual_m, preview.motion_scale
    else:
        _, steps = action_steps(profile.control, PERIOD_S)
        if kind == "gripper":
            requested_angle = np.interp(action[5], [-1., 1.], gripper_range)
            goal[5] = np.clip(requested_angle, prior[5] - steps[5], prior[5] + steps[5])
        else:
            axis, component = (4, 3) if kind == "roll" else (3, 4)
            goal[axis] += action[component] * steps[axis]
        goal = np.clip(goal, profile.low, profile.high)
    goal = rate_limited_targets(prior, goal, np.full_like(prior, STEP_RAD), uniform=True)
    validate_goal(goal, measured, prior, profile)
    solved, _ = tcp_pose(goal)
    if kind == "xyz" and np.any(action[:3]) and np.dot(solved - xyz, action[:3]) <= 0.:
        raise ValueError("candidate_tcp_opposes_requested_direction")
    return dict(
        test=kind, policy_action=action.tolist(), joint_names=list(JOINT_NAMES),
        measured_rad=measured.tolist(), prior_rad=prior.tolist(), joint_target_rad=goal.tolist(),
        joint_delta_rad=(goal - prior).tolist(), start_tcp_xyz_m=xyz.tolist(),
        requested_tcp_xyz_m=requested_tcp, candidate_tcp_xyz_m=solved.tolist(),
        ik_residual_m=residual, motion_scale=motion_scale,
    )


@dataclass(frozen=True)
class Feedback:
    stamp: int
    arrival: float
    value: object


class RosDiagnostic:
    def __init__(self, node, spin_once, execute):
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Header, String

        self.node, self.spin_once = node, spin_once
        self.joint_type, self.header_type = JointState, Header
        self.latest = {}
        sensors = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(JointState, JOINT_TOPIC, lambda msg: self.receive_joint(msg, JOINT_TOPIC), sensors)
        node.create_subscription(JointState, APPLIED_TARGET_TOPIC,
                                 lambda msg: self.receive_joint(msg, APPLIED_TARGET_TOPIC), 1)
        self.target_pub = self.heartbeat_pub = None
        if execute:
            for topic in (TARGET_TOPIC, HEARTBEAT_TOPIC, STATUS_TOPIC):
                if node.resolve_topic_name(topic) != topic:
                    raise ValueError(f"Diagnostic topic cannot be remapped: {topic}")
            node.create_subscription(String, STATUS_TOPIC, self.receive_status, 1)
            self.target_pub = node.create_publisher(JointState, TARGET_TOPIC, 1)
            self.heartbeat_pub = node.create_publisher(Header, HEARTBEAT_TOPIC, 1)

    def receive_joint(self, message, topic):
        record = joint_message_record(message, topic, self.node.get_clock().now().nanoseconds)
        self.cache_sample(topic, record["source_stamp_ns"], record["joint_position_rad"])

    def receive_status(self, message):
        try:
            status = json.loads(message.data)
            stamp = status["stamp_ns"]
        except (ValueError, KeyError, TypeError):
            return
        self.cache_sample(STATUS_TOPIC, stamp, status)

    def cache_sample(self, topic, stamp, value):
        saved = self.latest.get(topic)
        if stamp_is_fresh(stamp, self.node.get_clock().now().nanoseconds):
            if saved is None or stamp > saved.stamp or (stamp == saved.stamp and value is None):
                self.latest[topic] = Feedback(stamp, time.monotonic(), value)

    def read(self, topic):
        sample = self.latest.get(topic)
        if (sample is None or sample.value is None or time.monotonic() - sample.arrival > FEEDBACK_TIMEOUT_S
                or not stamp_is_fresh(sample.stamp, self.node.get_clock().now().nanoseconds)):
            return None
        return sample

    def spin(self):
        self.spin_once(self.node, timeout_sec=.02)

    def only_guarded_driver(self):
        endpoints = self.node.get_subscriptions_info_by_topic(TARGET_TOPIC)
        statuses = self.node.get_publishers_info_by_topic(STATUS_TOPIC)
        return ([e.node_name for e in endpoints] == [DRIVER_NAME] == [e.node_name for e in statuses]
                and self.target_pub.get_subscription_count() == 1 and self.heartbeat_pub.get_subscription_count() == 1
                and len(self.node.get_publishers_info_by_topic(TARGET_TOPIC)) == 1
                and len(self.node.get_publishers_info_by_topic(HEARTBEAT_TOPIC)) == 1)

    def heartbeat(self):
        message = self.header_type()
        message.stamp = self.node.get_clock().now().to_msg()
        self.heartbeat_pub.publish(message)

    def send_target(self, angles):
        message = self.joint_type()
        now = self.node.get_clock().now()
        message.header.stamp = now.to_msg()
        message.header.frame_id = "base_link"
        message.name = list(JOINT_NAMES)
        message.position = angles
        self.target_pub.publish(message)
        return now.nanoseconds


def wait_snapshot(io, execute, profile, clock):
    deadline = clock() + DISCOVERY_TIMEOUT_S
    heartbeat_at = float("-inf")
    while clock() < deadline:
        io.spin()
        joint = io.read(JOINT_TOPIC)
        applied = io.read(APPLIED_TARGET_TOPIC)
        if not execute and joint is not None:
            return joint, applied, None
        status = io.read(STATUS_TOPIC)
        if status is None or not io.only_guarded_driver():
            continue
        state = status.value
        if state.get("control_sha256") != profile.digest:
            raise ValueError("driver_control_profile_mismatch")
        if state.get("state") == "stop_unconfirmed":
            raise ValueError("driver_stop_unconfirmed")
        if state.get("state") != "armed" or joint is None or applied is None:
            continue
        arm_stamp = state.get("arm_stamp_ns")
        if state.get("heartbeat_ready") is True and type(arm_stamp) is int and arm_stamp > 0:
            return joint, applied, arm_stamp
        now = clock()
        if now >= heartbeat_at:
            io.heartbeat()
            heartbeat_at = now + HEARTBEAT_PERIOD_S
    raise ValueError("startup_timeout_waiting_for_feedback_or_armed_driver")


def await_stop(io, arm_stamp, clock):
    until = clock() + STOP_CONFIRM_S
    while clock() < until:
        io.spin()
        status = io.read(STATUS_TOPIC)
        if status is not None and status.value.get("arm_stamp_ns") == arm_stamp:
            if status.value.get("state") in ("disarmed", "stop_unconfirmed"):
                return status.value["state"] == "disarmed", status.value.get("reason")
    return False, "jetson_stop_status_unavailable"


def track_target(io, goal, sent_stamp, sent_at, arm_stamp, clock):
    until = sent_at + COMMAND_TIMEOUT_S
    heartbeat_at = sent_at
    while clock() < until:
        io.spin()
        now = clock()
        if now >= until:
            break
        joint, applied, status = [io.read(topic) for topic in (JOINT_TOPIC, APPLIED_TARGET_TOPIC, STATUS_TOPIC)]
        if joint is None or applied is None or status is None:
            raise ValueError("feedback_or_communication_lost")
        if (status.value.get("state") not in ("armed", "active")
                or status.value.get("arm_stamp_ns") != arm_stamp or not io.only_guarded_driver()):
            raise ValueError("guarded_driver_unavailable_or_stopped")
        acknowledged = status.value.get("accepted_stamp_ns") == sent_stamp
        if acknowledged and min(joint.arrival, applied.arrival) > sent_at:
            if (np.max(np.abs(np.asarray(applied.value) - goal)) <= ACK_TOL_RAD
                    and np.max(np.abs(np.asarray(joint.value) - goal)) <= TRACK_TOL_RAD):
                return joint.value
        if now >= heartbeat_at:
            io.heartbeat()
            heartbeat_at = now + HEARTBEAT_PERIOD_S
    raise ValueError("command_timeout_without_settled_feedback")


def run_once(io, kind, values, profile, *, execute=False, clock=time.monotonic):
    result = dict(mode="diagnostic", status="blocked", hardware_output=False)
    arm_stamp = None
    try:
        joint, applied, arm_stamp = wait_snapshot(io, execute, profile, clock)
        result.update(plan_action(kind, values, joint.value, joint.value if applied is None else applied.value, profile))
        result["prior_source"] = "measured_preview" if applied is None else "transmitted_target"
        if not execute:
            result["status"] = "dry_run"
            return result
        goal = np.asarray(result["joint_target_rad"])
        if np.max(np.abs(goal - result["prior_rad"])) < 1e-9:
            raise ValueError("zero_displacement")
        sent_at = clock()
        result["hardware_output"] = True
        sent_stamp = io.send_target(goal.tolist())
        result["measured_after_rad"] = track_target(io, goal, sent_stamp, sent_at, arm_stamp, clock)
        result["status"] = "settled"
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        result["reason"] = str(exc)
    finally:
        if arm_stamp is not None:
            confirmed, reason = await_stop(io, arm_stamp, clock)
            result.update(torque_off_confirmed=confirmed, stop_reason=reason)
            if not confirmed:
                result["status"] = "stop_unconfirmed"
    return result


def run_live(args, kind, values, profile):
    import rclpy
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=[])
    node = None
    try:
        node = rclpy.create_node("term_robot_action_diagnostic")
        io = RosDiagnostic(node, rclpy.spin_once, args.execute)
        return run_once(io, kind, values, profile, execute=args.execute)
    except (KeyboardInterrupt, ExternalShutdownException):
        return dict(mode="diagnostic", status="interrupted", hardware_output="unconfirmed" if args.execute else False)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=DEFAULT_CONTROL)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--joint-rad", type=float, nargs=6, metavar="RAD", help="Offline measured pose in team joint order")
    source.add_argument("--live", action="store_true", help="Use fresh ROS 2 joint feedback")
    parser.add_argument("--execute", action="store_true", help="Approve one bounded movement on a guarded Jetson driver")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--action", type=float, nargs=6, metavar="A", help="Normalized XYZ, roll, flex, gripper target")
    action.add_argument("--xyz", type=float, nargs=3, metavar="A", help="Move the TCP with wrist and gripper held")
    action.add_argument("--wrist-roll", dest="roll", type=float, metavar="A", help="Move only the wrist-roll joint")
    action.add_argument("--wrist-flex", dest="flex", type=float, metavar="A", help="Move only the wrist-flex joint")
    action.add_argument("--gripper", choices=("open", "close"), help="Take a small step toward the selected gripper limit")
    args = parser.parse_args()
    if args.execute and not args.live:
        parser.error("--execute requires --live and the guarded Jetson driver")
    kind, values = next((name, getattr(args, name)) for name in ("action", "xyz", "roll", "flex", "gripper")
                        if getattr(args, name) is not None)
    try:
        profile = Profile.load(args.control)
        if args.live:
            result = run_live(args, kind, values, profile)
        else:
            result = plan_action(kind, values, args.joint_rad, args.joint_rad, profile)
            result.update(mode="diagnostic", status="dry_run", hardware_output=False, prior_source="supplied_pose")
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))
    return 0 if result["status"] in ("dry_run", "settled") else 2


if __name__ == "__main__":
    raise SystemExit(main())
