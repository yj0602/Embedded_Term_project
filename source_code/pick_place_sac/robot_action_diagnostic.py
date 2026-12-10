"""Send the official ready pose through the same Week9 path as SAC."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import yaml

from .arm_io_feedback import COMM_TIMEOUT_S, DEFAULT_CONTROL, TARGET_TOPIC, TORQUE_SERVICE
from .real_robot_ik import DRIVER_SPEED_LIMITS_RAD_S, tcp_pose
from .record_robot_feedback import APPLIED_TARGET_TOPIC, JOINT_NAMES, JOINT_TOPIC, joint_message_record


PERIOD_S = .04
STARTUP_TIMEOUT_S = 8.
SERVICE_TIMEOUT_S = 2.
READY_RAD = np.array([0., -.767, 1.515, 0., 0., .2])
READY_TOL_RAD = .02


def print_record(record):
    print(json.dumps(record, allow_nan=False), flush=True)


@dataclass(frozen=True)
class Feedback:
    stamp: int
    arrival: float
    value: object
    received_ns: int = 0
    velocity: object = None
    velocity_source: str | None = None


def joint_velocity(position, velocity, stamp, previous, previous_stamp):
    if velocity is not None:
        return np.asarray(velocity), "driver"
    if previous is not None and position is not None:
        elapsed_ns = stamp - previous_stamp
        if 5_000_000 <= elapsed_ns <= 150_000_000:
            return (np.asarray(position) - previous) * (1e9 / elapsed_ns), "position_difference"
    return None, None


class RosJointControl:
    def __init__(self, node, spin_once, execute):
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import JointState

        self.node, self.spin_once = node, spin_once
        self.joint_type = JointState
        self.latest = {}
        sensors = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(JointState, JOINT_TOPIC, lambda msg: self.receive_joint(msg, JOINT_TOPIC), sensors)
        node.create_subscription(JointState, APPLIED_TARGET_TOPIC,
                                 lambda msg: self.receive_joint(msg, APPLIED_TARGET_TOPIC), 1)
        if execute:
            from std_srvs.srv import SetBool

            self.target_pub = self.node.create_publisher(JointState, TARGET_TOPIC, 1)
            self.torque_client = self.node.create_client(SetBool, TORQUE_SERVICE)
            self.torque_request = SetBool.Request

    def receive_joint(self, message, topic):
        record = joint_message_record(message, topic, self.node.get_clock().now().nanoseconds)
        stamp, value = record["source_stamp_ns"], record["joint_position_rad"]
        last = self.latest.get(topic)
        if not stamp or (last is not None and (stamp < last.stamp or (stamp == last.stamp and value is not None))):
            return
        velocity, source = None, None
        if topic == JOINT_TOPIC:
            velocity, source = joint_velocity(value, record["joint_velocity_rad_s"], stamp,
                                              None if last is None else last.value,
                                              None if last is None else last.stamp)
        self.latest[topic] = Feedback(stamp, time.monotonic(), value, record["received_ros_ns"], velocity, source)

    def read(self, topic):
        sample = self.latest.get(topic)
        if sample is not None and sample.value is not None and time.monotonic() - sample.arrival < COMM_TIMEOUT_S:
            return sample
        return None

    def spin(self, timeout=.02):
        self.spin_once(self.node, timeout_sec=timeout)

    def only_arm_driver(self):
        targets = self.node.get_subscriptions_info_by_topic(TARGET_TOPIC)
        applied = self.node.get_publishers_info_by_topic(APPLIED_TARGET_TOPIC)
        return ([e.node_name for e in targets] == [e.node_name for e in applied] == ["arm_io"]
                and self.torque_client.service_is_ready())

    def send_target(self, angles):
        message = self.joint_type()
        message.name = list(JOINT_NAMES)
        message.position = angles
        self.target_pub.publish(message)

    def set_torque(self, enabled):
        future = self.torque_client.call_async(self.torque_request(data=enabled))
        until = time.monotonic() + SERVICE_TIMEOUT_S
        while not future.done() and time.monotonic() < until:
            self.spin()
        if not future.done():
            raise RuntimeError("torque_service_response_unavailable")
        response = future.result()
        if not response.success:
            raise RuntimeError(response.message)
        return response.message


def run_targets(io, next_goal, *, execute=False, duration=None, emit=print_record, clock=time.monotonic):
    """Use one 40 ms JointState stream for direct targets and policy targets."""
    tick = clock()
    startup_deadline = tick + STARTUP_TIMEOUT_S
    started_at = None
    torque_requested = False
    sent = steps = 0
    reason, confirmed, stop_reason = "completed", None, None
    try:
        while True:
            while (remaining := tick - clock()) > 0.:
                io.spin(min(.02, remaining))
            now = clock()
            tick += PERIOD_S * (1 + max(0, int((now - tick) / PERIOD_S)))
            if started_at is not None and duration is not None and now - started_at >= duration:
                break
            joint = io.read(JOINT_TOPIC)
            applied = io.read(APPLIED_TARGET_TOPIC)
            if joint is None:
                if started_at is None and now < startup_deadline:
                    continue
                raise ValueError("joint_feedback_unavailable")
            if torque_requested and applied is None and now - started_at >= COMM_TIMEOUT_S:
                raise ValueError("applied_joint_feedback_unavailable")
            if execute and not torque_requested and not io.only_arm_driver():
                if now < startup_deadline:
                    continue
                raise ValueError("expected_one_week9_driver_with_applied_feedback")
            result = next_goal(joint, applied if applied is not None else joint)
            if result is None:
                if started_at is None and now < startup_deadline:
                    continue
                raise ValueError("control_input_unavailable")
            goal, row = result
            if execute:
                if not torque_requested:
                    torque_requested = True  # Still request OFF if ON was sent but its reply is lost.
                    io.set_torque(True)
                io.send_target(np.asarray(goal, dtype=float).tolist())
                sent += 1
            if started_at is None:
                started_at = clock()
            steps += 1
            emit(dict(step=steps, hardware_output=execute, **row))
    except StopIteration:
        pass
    except KeyboardInterrupt:
        reason = "interrupted"
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        reason = str(exc)
    finally:
        if torque_requested:
            try:
                stop_reason = io.set_torque(False)
                confirmed = True
            except (RuntimeError, KeyboardInterrupt) as exc:
                stop_reason = str(exc)
                confirmed = False
    return dict(reason=reason, steps=steps, commands_sent=sent, torque_off_confirmed=confirmed,
                stop_reason=stop_reason)


def ready_path_checker(control):
    """Check TCP bounds and moving-link contact with the modeled worktable."""
    import mujoco
    from .env import PickPlaceEnv

    with PickPlaceEnv() as env:
        model = env.model
    data = mujoco.MjData(model)
    joints = [model.joint(name) for name in JOINT_NAMES]
    indices = [int(joint.qposadr[0]) for joint in joints]
    moving_root = int(joints[0].bodyid[0])
    floor = model.geom("floor").id

    low, high = np.asarray([control["joint_limits_rad"][name] for name in JOINT_NAMES]).T
    lower, upper = np.asarray(control["tcp_workspace_m"]).T

    def check(pose):
        if not np.isfinite(pose).all() or np.any((pose < low) | (pose > high)):
            raise ValueError("joint_outside_limits")
        tcp, _ = tcp_pose(pose)
        if np.any((tcp < lower) | (tcp > upper)):
            raise ValueError(f"tcp_outside_workspace: {tcp.tolist()}")
        data.qpos[indices] = pose
        mujoco.mj_fwdPosition(model, data)
        for contact in data.contact:
            a, b = contact.geom
            if floor not in (a, b) or contact.dist > 0:
                continue
            body = model.geom_bodyid[b if a == floor else a]
            while body and body != moving_root:
                body = model.body_parentid[body]
            if body == moving_root:
                raise ValueError("ready_pose_modeled_worktable_contact")
        return tcp

    return check


def ready_path(start, check):
    start = np.asarray(start, dtype=float)
    start_tcp = check(start)
    delta = READY_RAD - start
    speeds = DRIVER_SPEED_LIMITS_RAD_S
    duration = np.max(np.abs(delta) / speeds)
    # Week9's nominal independent per-joint interpolation, sampled for the preview.
    points = [check(start + np.clip(delta, -speeds * t, speeds * t))
              for t in np.linspace(0., duration, max(2, int(np.ceil(duration * 60)) + 1))]
    return dict(goal_rad=READY_RAD.tolist(), start_tcp_xyz_m=start_tcp.tolist(),
                goal_tcp_xyz_m=points[-1].tolist(), min_tcp_z_m=float(min(xyz[2] for xyz in points)))


def ready_feedback(joints):
    return dict(measured_rad=list(joints), max_ready_error_rad=float(np.max(np.abs(READY_RAD - joints))))


def run_ready(io, check, *, execute=False, clock=time.monotonic):
    path = None
    final = {}

    def next_goal(joint, _applied):
        nonlocal path
        if path is None:
            path = ready_path(joint.value, check)
        final.update(ready_feedback(joint.value))
        if not execute or final["max_ready_error_rad"] <= READY_TOL_RAD:
            raise StopIteration
        return READY_RAD, {}

    result = run_targets(io, next_goal, execute=execute, emit=lambda _: None, clock=clock)
    if result["reason"] == "completed":
        result["status"] = "settled" if execute else "dry_run"
    return dict(result, hardware_output=bool(result["commands_sent"]), **(path or {}), **final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=DEFAULT_CONTROL)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--live", action="store_true")
    source.add_argument("--joint-rad", nargs=6, type=float, metavar="RAD")
    parser.add_argument("--ready-pose", action="store_true", help="Use the official preparation pose (default)")
    parser.add_argument("--execute", action="store_true", help="Enable torque and send the ready pose")
    args = parser.parse_args()
    if args.execute and not args.live:
        parser.error("--execute requires --live")
    try:
        check = ready_path_checker(yaml.safe_load(args.control.read_text(encoding="utf-8")))
        if args.live:
            import rclpy
            from rclpy.signals import SignalHandlerOptions

            rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
            node = rclpy.create_node("term_ready_pose")
            try:
                result = run_ready(RosJointControl(node, rclpy.spin_once, args.execute), check, execute=args.execute)
            finally:
                node.destroy_node()
                rclpy.shutdown()
        else:
            result = dict(status="dry_run", reason="completed", hardware_output=False,
                          **ready_path(args.joint_rad, check))
    except (OSError, TypeError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))
    print_record(result)
    return 0 if (result["reason"] == "completed"
                 and (not result["hardware_output"] or result["torque_off_confirmed"])) else 2


if __name__ == "__main__":
    raise SystemExit(main())
