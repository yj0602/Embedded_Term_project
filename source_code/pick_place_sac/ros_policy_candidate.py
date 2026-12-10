"""Preview, replay, or stream Sensor36 Actions on the 40 ms policy schedule."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

from mujoco import mju_mat2Quat
import numpy as np

from perception.policy_adapter import record_to_cube_detection

from .action_mapping import validate_action
from .diagnostic_protocol import (
    DEFAULT_CONTROL, HEARTBEAT_TIMEOUT_S, PERIOD_S, POLICY_TRIAL_S, STATUS_TOPIC, Profile, validate_policy_goal,
)
from .observation import CubeDetection
from .policy_adapter import PolicyRobotDryRun
from .real_robot_feedback import FeedbackFrame, MAX_CLOCK_LEAD_NS, NS_PER_SECOND, positive_ns, read_jsonl, vector
from .real_robot_ik import ARM_TARGET_LEAD_RAD, preview_target, tcp_pose
from .record_robot_feedback import (
    APPLIED_TARGET_TOPIC, JOINT_NAMES, JOINT_TOPIC, MAX_TARGET_AGE_NS, joint_message_record, ordered_values,
)
from .robot_action_diagnostic import STOP_CONFIRM_S, RosDiagnostic, await_stop, joint_velocity, wait_snapshot


PERIOD_NS = round(PERIOD_S * NS_PER_SECOND)
JOINT_MAX_AGE_NS = 200_000_000
CUBE_TOPIC = "/pickplace/cube"
CANDIDATE_TOPIC = "/pickplace/policy_candidate"


@dataclass(frozen=True)
class Sample:
    stamp: int
    received: int
    value: object

    def age_ms(self, now):
        return (now - self.stamp) / 1e6

    def issue(self, now, limit_ns, *, receipt_age=False):
        stamp = self.received if receipt_age else self.stamp
        if stamp > now or self.received > now:
            return "future"
        if now - stamp > limit_ns:
            return "stale"
        return None


class CubeSnapshot:
    """Use the newest received image, retaining its capture time across policy ticks."""

    def __init__(self):
        self.detection = None

    def detect(self):
        return self.detection

    def update(self, _frame):
        # The policy timer prepares the snapshot before invoking the shared replay code.
        pass


class CandidateLoop:
    """Keep timestamped sensor snapshots and reuse the existing no-output policy runner."""

    def __init__(self, bundle, *, assume_stationary_hold=False, receipt_age=False):
        self.runner = PolicyRobotDryRun(bundle, period_s=PERIOD_S, assume_stationary_hold=assume_stationary_hold)
        if self.runner.policy.kind != "sensor36" or not math.isclose(self.runner.trained_period_s, PERIOD_S, abs_tol=1e-9):
            raise ValueError("A 40 ms Sensor36 policy bundle is required")
        self.runner.reset()
        self.runner.vision = CubeSnapshot()
        self.cube_max_age_ns = round(self.runner.config["observation"]["age_limit_s"] * NS_PER_SECOND)
        self.joint = self.target = self.cube = None
        self.origin = self.last_tick_ros = self.last_tick_steady = None
        self.clock_rewound = False
        self.velocity = self.velocity_source = None
        self.policy_tick_skipped = False
        self.receipt_age = receipt_age

    @staticmethod
    def _joint_vector(record, field):
        names = record.get("joint_names")
        if not isinstance(names, (list, tuple)) or not all(isinstance(name, str) for name in names):
            return None
        values = vector(record.get(field), len(names))
        if values is None:
            return None
        ordered = ordered_values(names, values)
        return None if ordered is None else np.asarray(ordered)

    def ingest_feedback(self, record):
        stamp = positive_ns(record, "source_stamp_ns")
        received = positive_ns(record, "received_ros_ns")
        if stamp is None or received is None or (not self.receipt_age and stamp - received > MAX_CLOCK_LEAD_NS):
            return
        if record.get("topic") == APPLIED_TARGET_TOPIC:
            target = self._joint_vector(record, "joint_position_rad")
            self._set_target(stamp, received, target)
        if record.get("topic") != JOINT_TOPIC:
            return
        if self.joint is not None and stamp <= self.joint.stamp:
            return
        position = self._joint_vector(record, "joint_position_rad")
        self.velocity, self.velocity_source = joint_velocity(
            position, self._joint_vector(record, "joint_velocity_rad_s"), stamp,
            None if self.joint is None else self.joint.value,
            None if self.joint is None else self.joint.stamp,
        )
        self.joint = Sample(stamp, received, position)
        if "last_applied_target_rad" in record:
            target_stamp = positive_ns(record, "last_applied_target_stamp_ns")
            target = self._joint_vector(record, "last_applied_target_rad")
            if target_stamp is not None and 0 <= stamp - target_stamp <= MAX_TARGET_AGE_NS:
                self._set_target(target_stamp, received, target)
            elif self.target is not None and self.target.stamp <= stamp:
                self._set_target(self.target.stamp, received, None)

    def _set_target(self, stamp, received, value):
        if self.target is None or stamp > self.target.stamp or (stamp == self.target.stamp and value is None):
            self.target = Sample(stamp, received, value)

    def ingest_cube(self, record, received_ns):
        stamp_s = record.get("stamp_s")
        if not isinstance(stamp_s, (int, float)) or not 0 <= stamp_s <= (received_ns + MAX_CLOCK_LEAD_NS) / NS_PER_SECOND:
            return
        stamp = round(stamp_s * NS_PER_SECOND)
        detection = (record_to_cube_detection(record, 0.)
                     if stamp and vector(record.get("center_xyz_m"), 3) is not None else None)
        if stamp == 0 and record.get("valid") is False:
            # The camera watchdog may lack a capture stamp. Keep the previous order boundary.
            stamp = self.cube.stamp if self.cube is not None else 0
        if self.cube is None or stamp > self.cube.stamp or (stamp == self.cube.stamp and detection is None):
            self.cube = Sample(stamp, received_ns, detection)

    def _update_vision(self, now):
        snapshot = self.runner.vision
        snapshot.detection = None
        if self.cube is None:
            return "missing"
        if self.cube.value is None:
            return "invalid"
        issue = self.cube.issue(now, self.cube_max_age_ns)
        if issue:
            return issue
        if self.origin is None or self.cube.stamp < self.origin:
            return "before_episode"
        detection = self.cube.value
        snapshot.detection = CubeDetection(detection.plane_xy_m, detection.yaw_rad,
                                           (self.cube.stamp - self.origin) / NS_PER_SECOND)
        return "fresh"

    def tick(self, now, steady, *, mode, action_only=False, snapshot=None):
        joint, target, velocity, velocity_source = (
            (self.joint, self.target, self.velocity, self.velocity_source) if snapshot is None else snapshot
        )
        started = time.perf_counter()
        interval = None if self.last_tick_steady is None else (steady - self.last_tick_steady) / 1e6
        clock_paused = self.last_tick_ros == now
        self.clock_rewound |= self.last_tick_ros is not None and now < self.last_tick_ros
        self.last_tick_ros, self.last_tick_steady = now, steady
        issues = []
        q = xyz = quaternion = None
        if self.clock_rewound:
            issues.append("ros_clock_rewound")
        elif clock_paused:
            issues.append("ros_clock_not_advancing")
        if joint is None:
            issues.append("joint_feedback_missing")
        else:
            issue = joint.issue(now, JOINT_MAX_AGE_NS, receipt_age=self.receipt_age)
            if issue:
                issues.append(f"joint_feedback_{issue}")
            elif joint.value is None:
                issues.append("invalid_joint_position_or_names")
            elif velocity is None or not np.isfinite(velocity).all():
                issues.append("joint_velocity_unavailable")
            else:
                q = joint.value
                xyz, rotation = tcp_pose(q)
                wxyz = np.zeros(4)
                mju_mat2Quat(wxyz, rotation.ravel())
                quaternion = wxyz[[1, 2, 3, 0]]
                if self.origin is None:
                    self.origin = joint.received if self.receipt_age else joint.stamp
                    if self.cube is not None and self.cube.value is not None and not self.cube.issue(now, self.cube_max_age_ns):
                        self.origin = min(self.origin, self.cube.stamp)
        target_issue = "missing" if target is None else target.issue(
            now, MAX_TARGET_AGE_NS, receipt_age=self.receipt_age)
        if target_issue is None and target.value is None:
            target_issue = "invalid"
        if target_issue in ("stale", "future"):
            issues.append(f"applied_target_{target_issue}")
        prior = target if target_issue is None else None
        vision_status = self._update_vision(now)
        elapsed = None if self.origin is None else (now - self.origin) / NS_PER_SECOND
        frame = FeedbackFrame(
            stamp_ns=None if joint is None else joint.stamp,
            received_ros_ns=now, time_s=elapsed, position=q,
            velocity=velocity if q is not None else None,
            velocity_source=velocity_source, last_target=None if prior is None else prior.value,
            last_target_stamp_ns=None if prior is None else prior.stamp,
            pose_stamp_ns=None if xyz is None else joint.stamp, tcp_xyz_m=xyz,
            quaternion_xyzw=quaternion, issues=tuple(issues),
        )
        skipped_periods = int(self.policy_tick_skipped)
        if interval is not None:
            skipped_periods += max(0, round(interval / (PERIOD_S * 1000)) - 1)
        if skipped_periods:
            self.runner.policy.advance_sensor_time(PERIOD_S * skipped_periods)
        result = self.runner.preview(frame, action_only=True) if action_only else self.runner.preview(frame)
        self.policy_tick_skipped = not result["policy_called"]
        return dict(
            **{key: value for key, value in result.items() if key != "mode"},
            mode=mode, ros_stamp_ns=now, control_interval_ms=interval,
            skipped_policy_periods=skipped_periods,
            control_work_ms=(time.perf_counter() - started) * 1000,
            joint_age_ms=None if joint is None else joint.age_ms(now),
            joint_transit_ms=None if joint is None else joint.age_ms(joint.received),
            target_age_ms=None if target is None else target.age_ms(now),
            target_feedback=target_issue or "fresh",
            cube_age_ms=None if self.cube is None or not self.cube.stamp else self.cube.age_ms(now),
            cube_transit_ms=None if self.cube is None or not self.cube.stamp else self.cube.age_ms(self.cube.received),
            cube_feedback=vision_status, tcp_source="joint_sample_fk",
        )


def replay(loop, feedback, vision):
    events = []
    for kind, records in (("feedback", feedback), ("cube", vision)):
        for record in records:
            received = positive_ns(record, "received_ros_ns")
            if received is None and kind == "cube":
                stamp = record.get("stamp_s")
                if isinstance(stamp, (int, float)) and math.isfinite(stamp) and stamp > 0:
                    received = round(stamp * NS_PER_SECOND)
            if received is not None:
                events.append((received, kind, record))
    events.sort(key=lambda event: event[0])
    joint_arrivals = [stamp for stamp, kind, record in events if kind == "feedback" and record.get("topic") == JOINT_TOPIC]
    if not joint_arrivals:
        raise ValueError("Replay requires timestamped joint feedback")
    index = 0
    first = max(events[0][0], joint_arrivals[0] - PERIOD_NS)
    last = joint_arrivals[-1]
    ticks = min((last - first + PERIOD_NS - 1) // PERIOD_NS + 1,
                math.ceil(loop.runner.max_time_s / PERIOD_S) + 1)
    for tick in range(ticks):
        now = first + tick * PERIOD_NS
        while index < len(events) and events[index][0] <= now:
            received, kind, record = events[index]
            if kind == "feedback":
                loop.ingest_feedback(record)
            else:
                loop.ingest_cube(record, received)
            index += 1
        yield loop.tick(now, tick * PERIOD_NS, mode="offline_candidate")


def print_record(result):
    print(json.dumps(result, allow_nan=False), flush=True)


def stop_policy_session(io, session, clock):
    status = io.read(STATUS_TOPIC)
    if session is None:
        deadline = clock() + STOP_CONFIRM_S
        while clock() < deadline:
            if status is not None and io.only_guarded_driver():
                if status.value.get("state") == "disarmed":
                    return True, status.value.get("reason")
                if status.value.get("state") == "armed" and status.value.get("session"):
                    session = status.value["session"]
                    break
            io.spin()
            status = io.read(STATUS_TOPIC)
        if session is None:
            return False, "armed_session_not_confirmed"
    if status is None or (status.value.get("session") == session and status.value.get("state") != "disarmed"):
        io.request_stop()
    return await_stop(io, session, clock)


def run_stream(io, profile, next_action, *, execute=False, duration=POLICY_TRIAL_S, limits=None,
               emit=print_record, clock=time.monotonic):
    """Use the same measured-TCP/applied-target mapping for every Action source."""
    session = last_ticket = acknowledged = awaiting_since = None
    source_done = False
    reason, confirmed, stop_reason = "completed", None, None
    sent = steps = 0
    outside_workspace = None
    if limits is None:
        limits = profile.low, profile.high
    try:
        _, _, initial = wait_snapshot(io, execute, profile, clock, policy_control=True)
        if execute:
            session = initial["session"]
        tick = clock()
        deadline = tick + duration
        while tick < deadline:
            while (remaining := tick - clock()) > 0.:
                io.spin(min(.02, remaining))
            now = clock()
            # Preserve the 40 ms grid, skipping missed slots without replaying Actions in a burst.
            tick += PERIOD_S * (1 + max(0, int((now - tick) / PERIOD_S)))
            if now >= deadline:
                break
            joint = io.read(JOINT_TOPIC)
            if joint is None:
                raise ValueError("joint_feedback_timeout")
            measured = np.asarray(joint.value, dtype=float)
            if execute:
                status = io.read(STATUS_TOPIC)
                if status is None:
                    raise ValueError("driver_status_timeout")
                state = status.value
                if state.get("session") != session or state.get("state") not in ("armed", "active"):
                    raise ValueError(state.get("reason") or "driver_session_ended")
                accepted = state.get("accepted_ticket")
                if accepted != acknowledged:
                    acknowledged = accepted
                    awaiting_since = None if accepted == last_ticket else now
                if awaiting_since is not None and now - awaiting_since >= HEARTBEAT_TIMEOUT_S:
                    raise ValueError("policy_command_accept_timeout")
                if source_done and last_ticket == acknowledged:
                    break
                ticket = state.get("ticket")
                if source_done or not ticket or ticket == last_ticket or not state.get("ready_for_target"):
                    continue
                applied, applied_sample = state.get("applied_rad"), status
                if vector(applied, len(JOINT_NAMES)) is None:
                    raise ValueError("invalid_driver_applied_target")
            else:
                previous = io.read(APPLIED_TARGET_TOPIC)
                applied_sample = joint if previous is None else previous
                applied = applied_sample.value
            prior = np.asarray(applied, dtype=float)
            xyz, _ = tcp_pose(measured)
            if np.any((xyz < profile.workspace[:, 0]) | (xyz > profile.workspace[:, 1])):
                outside_workspace = dict(tcp_xyz_m=xyz.tolist(), tcp_workspace_m=profile.workspace.tolist())
                raise ValueError("tcp_outside_workspace")
            try:
                action = next_action(joint, Sample(applied_sample.stamp, applied_sample.received_ns, prior))
            except StopIteration:
                if not execute or last_ticket == acknowledged:
                    break
                source_done = True
                continue
            if action is None:
                if not steps:
                    continue  # Wait for enough real samples to initialize a policy observation.
                raise ValueError("policy_observation_unavailable")
            action = validate_action(action, 6)
            preview = preview_target(action, xyz, prior, limits, profile.control, PERIOD_S, measured_joints=measured)
            goal = preview.targets_rad
            if goal is None:
                raise ValueError(preview.reason)
            arm_lead = ARM_TARGET_LEAD_RAD if np.any(action[:3]) else None
            validate_policy_goal(goal, measured, prior, profile, arm_lead=arm_lead)
            if execute:
                io.send_target(goal.tolist(), ticket)
                last_ticket = ticket
                if awaiting_since is None:
                    awaiting_since = clock()
                sent += 1
            steps += 1
            emit(dict(step=steps, hardware_output=execute, action=action.tolist(), goal_rad=goal.tolist(),
                      measured_rad=measured.tolist(), applied_rad=prior.tolist(), tcp_xyz_m=xyz.tolist(),
                      requested_tcp_xyz_m=preview.requested_tcp_xyz_m.tolist(),
                      goal_tcp_xyz_m=preview.solved_tcp_xyz_m.tolist(),
                      applied_tcp_xyz_m=tcp_pose(prior)[0].tolist(),
                      tracking_error_rad=np.abs(prior - measured).tolist(), joint_age_ms=(now - joint.arrival) * 1000.))
        if not steps:
            raise ValueError("no_policy_actions_executed")
        if source_done and last_ticket != acknowledged:
            status = io.read(STATUS_TOPIC)
            if status is None or status.value.get("accepted_ticket") != last_ticket:
                raise ValueError("policy_last_command_unconfirmed")
    except KeyboardInterrupt:
        reason = "interrupted"
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        reason = str(exc)
    finally:
        if execute:
            confirmed, stop_reason = stop_policy_session(io, session, clock)
    result = dict(reason=reason, commands_sent=sent, steps=steps, torque_off_confirmed=confirmed, stop_reason=stop_reason)
    if outside_workspace is not None:
        result.update(outside_workspace)
    emit(result)
    return result


def stream(args):
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from std_msgs.msg import String

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = io = None
    try:
        node = rclpy.create_node("term_sensor36_policy_stream")
        io = RosDiagnostic(node, rclpy.spin_once, args.execute, policy_control=True)
        if not 0. < args.duration <= POLICY_TRIAL_S:
            raise ValueError(f"stream duration must be in (0, {POLICY_TRIAL_S:g}] seconds")
        loop = None
        limits = None
        if args.actions is not None:
            rows = json.loads(args.actions.read_text(encoding="utf-8"))
            if not isinstance(rows, list) or not rows:
                raise ValueError("--actions requires a nonempty JSON array of 6D Actions")
            actions = iter([validate_action(row, 6) for row in rows])
            profile = Profile.load(DEFAULT_CONTROL)
        else:
            import torch

            torch.set_num_threads(1)
            loop = CandidateLoop(args.bundle, receipt_age=True)
            limits = loop.runner.limits
            profile = Profile.load(args.bundle / "policy_control.yaml")

        def next_action(joint, target):
            if loop is None:
                return next(actions)
            now = node.get_clock().now().nanoseconds
            if not loop.runner.policy.calls and (
                loop.cube is None or loop.cube.value is None or loop.cube.issue(now, loop.cube_max_age_ns)
            ):
                return None
            snapshot = (Sample(joint.stamp, joint.received_ns, np.asarray(joint.value)),
                        target, joint.velocity, joint.velocity_source)
            row = loop.tick(now, time.monotonic_ns(), mode="policy_stream", action_only=True, snapshot=snapshot)
            if row["status"] == "action":
                return row["action"]
            if set(row.get("reasons", ())) == {"joint_velocity_unavailable"}:
                return None
            raise ValueError(",".join(row.get("reasons", ())) or "policy_action_unavailable")

        if loop is not None:
            def receive_cube(message):
                try:
                    payload = json.loads(message.data)
                except ValueError:
                    return
                if isinstance(payload, dict):
                    loop.ingest_cube(payload, node.get_clock().now().nanoseconds)

            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            node.create_subscription(String, CUBE_TOPIC, receive_cube, qos)
        result = run_stream(io, profile, next_action, execute=args.execute, duration=args.duration, limits=limits)
        return 0 if result["reason"] in ("completed", "interrupted") and (
            not args.execute or result["torque_off_confirmed"]) else 2
    except (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError, KeyboardInterrupt):
        if args.execute and io is not None:
            confirmed, reason = stop_policy_session(io, None, time.monotonic)
            print_record(dict(torque_off_confirmed=confirmed, stop_reason=reason))
        raise
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def live(loop, *, duration, publish_candidates):
    import rclpy
    from rclpy.clock import Clock, ClockType
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String

    rclpy.init(args=[])
    node = None
    try:
        node = rclpy.create_node("term_sensor36_policy_candidate")
        if publish_candidates and node.resolve_topic_name(CANDIDATE_TOPIC) != CANDIDATE_TOPIC:
            raise ValueError("The candidate output topic cannot be remapped")
        publisher = node.create_publisher(String, CANDIDATE_TOPIC, 1) if publish_candidates else None

        def now():
            return node.get_clock().now().nanoseconds

        def receive_joint(message, topic):
            loop.ingest_feedback(joint_message_record(message, topic, now()))

        def receive_cube(message):
            received = now()
            try:
                payload = json.loads(message.data)
            except ValueError:
                return
            if isinstance(payload, dict):
                loop.ingest_cube(payload, received)

        def tick():
            row = loop.tick(now(), time.monotonic_ns(), mode="live_candidate")
            print_record(row)
            if publisher is not None and row["status"] == "candidate":
                publisher.publish(String(data=json.dumps(row, allow_nan=False)))

        input_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        target_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        node.create_subscription(JointState, JOINT_TOPIC, lambda msg: receive_joint(msg, JOINT_TOPIC), input_qos)
        node.create_subscription(JointState, APPLIED_TARGET_TOPIC,
                                 lambda msg: receive_joint(msg, APPLIED_TARGET_TOPIC), target_qos)
        node.create_subscription(String, CUBE_TOPIC, receive_cube, input_qos)
        steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        node.create_timer(PERIOD_S, tick, clock=steady_clock)
        deadline = time.monotonic() + duration
        while rclpy.ok() and (remaining := deadline - time.monotonic()) > 0:
            rclpy.spin_once(node, timeout_sec=min(.1, remaining))
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    ros = modes.add_parser("live", help="Subscribe to live sensors and log candidates")
    offline = modes.add_parser("replay", help="Replay logs without importing ROS 2")
    online = modes.add_parser("stream", help="Run direct or SAC Actions at 40 ms (Dry-run by default)")
    source = online.add_mutually_exclusive_group(required=True)
    source.add_argument("--actions", type=Path, help="JSON array of normalized six-axis Actions")
    source.add_argument("--bundle", type=Path, help="Sensor36 SAC policy bundle")
    online.add_argument("--execute", action="store_true", help="Publish to the armed Jetson policy-control driver")
    online.add_argument("--duration", type=float, default=POLICY_TRIAL_S)
    for mode in (ros, offline):
        mode.add_argument("--bundle", type=Path, required=True)
        mode.add_argument("--assume-stationary-hold", action="store_true",
                          help="Use a labeled stationary pose as prior when a sent target is unavailable")
    ros.add_argument("--duration", type=float, default=30., help="Wall-clock run length in seconds")
    ros.add_argument("--publish-candidates", action="store_true", help=f"Publish JSON on {CANDIDATE_TOPIC}")
    offline.add_argument("--feedback", type=Path, required=True)
    offline.add_argument("--vision", type=Path)
    args = parser.parse_args()

    try:
        if args.mode == "stream":
            return stream(args)
        import torch

        torch.set_num_threads(1)
        loop = CandidateLoop(args.bundle, assume_stationary_hold=args.assume_stationary_hold)
        if args.mode == "live":
            if not math.isfinite(args.duration) or args.duration <= 0:
                parser.error("--duration must be finite and positive")
            live(loop, duration=args.duration, publish_candidates=args.publish_candidates)
            return 0
        vision = []
        if args.vision:
            with args.vision.open(encoding="utf-8") as vision_file:
                vision = list(read_jsonl(vision_file))
        candidates = 0
        with args.feedback.open(encoding="utf-8") as feedback_file:
            for row in replay(loop, read_jsonl(feedback_file), vision):
                print_record(row)
                candidates += row["status"] == "candidate"
        return 0 if candidates else 2
    except (OSError, ValueError, TypeError, KeyError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
