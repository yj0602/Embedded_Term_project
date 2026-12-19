"""Send the official ready pose through the same Week9 path as SAC."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import yaml

from .arm_io_feedback import (
    COMM_TIMEOUT_S, DEFAULT_CONTROL, HOLD_SERVICE, POLICY_PERIOD_S, POLICY_TARGET_FRAME, READY_RAD, READY_TARGET_FRAME,
    READY_WAYPOINT_RAD, TARGET_TOPIC, TORQUE_SERVICE, WorktableClearance, WorktableInterference, load_worktable_z_mm,
)
from .real_robot_ik import DRIVER_SPEED_LIMITS_RAD_S, tcp_pose
from .record_robot_feedback import APPLIED_TARGET_TOPIC, JOINT_NAMES, JOINT_TOPIC, joint_message_record


PERIOD_S = POLICY_PERIOD_S
STARTUP_TIMEOUT_S = 8.
SERVICE_TIMEOUT_S = 2.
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
            from std_srvs.srv import SetBool, Trigger

            self.target_pub = self.node.create_publisher(JointState, TARGET_TOPIC, 1)
            self.torque_client = self.node.create_client(SetBool, TORQUE_SERVICE)
            self.torque_request = SetBool.Request
            self.hold_client = self.node.create_client(Trigger, HOLD_SERVICE)
            self.hold_request = Trigger.Request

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
                and self.torque_client.service_is_ready() and self.hold_client.service_is_ready())

    def send_target(self, angles, *, preparing=False, policy=False):
        message = self.joint_type()
        if preparing:
            message.header.frame_id = READY_TARGET_FRAME
        elif policy:
            message.header.frame_id = POLICY_TARGET_FRAME
        message.name = list(JOINT_NAMES)
        message.position = angles
        self.target_pub.publish(message)

    def _service(self, client, request, name):
        future = client.call_async(request)
        until = time.monotonic() + SERVICE_TIMEOUT_S
        while not future.done() and time.monotonic() < until:
            self.spin()
        if not future.done():
            raise RuntimeError(f"{name}_service_response_unavailable")
        return future.result()

    def set_torque(self, enabled):
        response = self._service(self.torque_client, self.torque_request(data=enabled), "torque")
        if not response.success:
            raise RuntimeError(response.message)
        return response.message

    def hold(self):
        response = self._service(self.hold_client, self.hold_request(), "hold")
        return response.success, response.message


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
                    torque_requested = True  # Also request hold if the ON reply is lost.
                    io.set_torque(True)
                io.send_target(np.asarray(goal, dtype=float).tolist(), preparing=row["phase"] == "prepare",
                               policy=row["phase"] == "policy")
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
                confirmed, stop_reason = io.hold()
            except (Exception, KeyboardInterrupt) as exc:
                stop_reason = str(exc) or "hold_interrupted"
                confirmed = False
            if reason == "completed" and stop_reason != "holding":
                reason = stop_reason
    return dict(reason=reason, steps=steps, commands_sent=sent, hold_confirmed=confirmed,
                stop_reason=stop_reason)


def ready_path_checker(control, worktable_z_mm=None):
    """Check links and jaws against one plane in base_link."""
    import mujoco
    from .env import PickPlaceEnv

    with PickPlaceEnv() as env:
        model = env.model
        floor = model.geom("floor").id
        worktable = WorktableClearance(env.surface_z_m * 1000 if worktable_z_mm is None else worktable_z_mm)
        model.geom_pos[floor] += env._base_rotation()[:, 2] * (worktable.safe_z_m - env.surface_z_m)
    data = mujoco.MjData(model)
    mujoco.mj_setConst(model, data)
    joints = [model.joint(name) for name in JOINT_NAMES]
    indices = [int(joint.qposadr[0]) for joint in joints]
    moving_root = int(joints[0].bodyid[0])
    jaw_bodies = {model.body(name).id for name in ("gripper", "moving_jaw_so101_v1")}

    low, high = np.asarray([control["joint_limits_rad"][name] for name in JOINT_NAMES]).T

    def check(pose):
        if not np.isfinite(pose).all() or np.any((pose < low) | (pose > high)):
            raise ValueError("joint_outside_limits")
        data.qpos[indices] = pose
        mujoco.mj_fwdPosition(model, data)
        for contact in data.contact:
            a, b = contact.geom
            if floor not in (a, b) or contact.dist > 0:
                continue
            body = model.geom_bodyid[b if a == floor else a]
            if body in jaw_bodies:
                continue
            while body and body != moving_root:
                body = model.body_parentid[body]
            if body == moving_root:
                raise WorktableInterference("ready_pose_modeled_worktable_contact")
        xyz, rotation = tcp_pose(pose)
        worktable.check(pose, xyz, rotation)
        return xyz

    return check


def _ready_segment(start, goal, check, start_tcp):
    delta = goal - start
    speeds = DRIVER_SPEED_LIMITS_RAD_S
    duration = np.max(np.abs(delta) / speeds)
    # Week9's nominal independent per-joint interpolation, sampled for the preview.
    times = np.linspace(0., duration, max(2, int(np.ceil(duration * 60)) + 1))
    return [start_tcp, *(check(start + np.clip(delta, -speeds * t, speeds * t)) for t in times[1:])]


class ReadyMove:
    """Preflight the selected route and advance after feedback reaches the waypoint."""

    def __init__(self, start, check):
        start = np.asarray(start, dtype=float)
        start_tcp = check(start)
        self.check = check
        self.goal = READY_RAD
        try:
            points = _ready_segment(start, READY_RAD, check, start_tcp)
        except WorktableInterference:
            points = _ready_segment(start, READY_WAYPOINT_RAD, check, start_tcp)
            points += _ready_segment(READY_WAYPOINT_RAD, READY_RAD, check, points[-1])[1:]
            self.goal = READY_WAYPOINT_RAD
        self.path = dict(goal_rad=READY_RAD.tolist(), start_tcp_xyz_m=points[0].tolist(),
                         goal_tcp_xyz_m=points[-1].tolist(), min_tcp_z_m=float(min(xyz[2] for xyz in points)),
                         waypoint_rad=None if self.goal is READY_RAD else self.goal.tolist())

    def update(self, joint, applied):
        if (self.goal is READY_WAYPOINT_RAD and applied is not joint
                and max(np.max(np.abs(self.goal - sample.value)) for sample in (joint, applied)) <= READY_TOL_RAD):
            measured = np.asarray(joint.value)
            _ready_segment(measured, READY_RAD, self.check, self.check(measured))
            self.goal = READY_RAD
        return self.goal


def ready_path(start, check):
    return ReadyMove(start, check).path


def ready_feedback(joints):
    return dict(measured_rad=list(joints), max_ready_error_rad=float(np.max(np.abs(READY_RAD - joints))))


def run_ready(io, check, *, execute=False, clock=time.monotonic):
    move = None
    final = {}

    def next_goal(joint, applied):
        nonlocal move
        if move is None:
            move = ReadyMove(joint.value, check)
        final.update(ready_feedback(joint.value))
        if not execute or final["max_ready_error_rad"] <= READY_TOL_RAD:
            raise StopIteration
        return move.update(joint, applied), dict(phase="prepare")

    result = run_targets(io, next_goal, execute=execute, emit=lambda _: None, clock=clock)
    if result["reason"] == "completed":
        result["status"] = "settled" if execute else "dry_run"
    return dict(result, hardware_output=bool(result["commands_sent"]), **(move.path if move else {}), **final)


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
        check = ready_path_checker(yaml.safe_load(args.control.read_text(encoding="utf-8")),
                                   load_worktable_z_mm())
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
    except (OSError, TypeError, ValueError, KeyError, ImportError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    print_record(result)
    return 0 if (result["reason"] == "completed"
                 and (not result["hardware_output"] or result["hold_confirmed"])) else 2


if __name__ == "__main__":
    raise SystemExit(main())
