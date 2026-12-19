"""Preview, replay, or stream Sensor36 Actions on the 40 ms policy schedule."""

import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import time

from mujoco import mju_mat2Quat
import numpy as np
import yaml

from perception.policy_adapter import record_to_cube_detection

from .action_mapping import validate_action
from .arm_io_feedback import DEFAULT_CONTROL, load_worktable_z_mm
from .observation import CubeDetection
from .policy_adapter import PolicyRobotDryRun
from .real_robot_feedback import FeedbackFrame, MAX_CLOCK_LEAD_NS, NS_PER_SECOND, positive_ns, read_jsonl, vector
from .real_robot_ik import DRIVER_SPEED_LIMITS_RAD_S, preview_target, tcp_pose
from .record_robot_feedback import (
    APPLIED_TARGET_TOPIC, JOINT_NAMES, JOINT_TOPIC, MAX_TARGET_AGE_NS, joint_message_record, ordered_values,
)
from .robot_action_diagnostic import (
    PERIOD_S, READY_RAD, READY_TOL_RAD, STARTUP_TIMEOUT_S, ReadyMove, RosJointControl, joint_velocity,
    ready_feedback, ready_path_checker, run_targets,
)


PERIOD_NS = round(PERIOD_S * NS_PER_SECOND)
POLICY_TRIAL_S = 30.
# Measured gripper angle -> the angle the policy saw in simulation. Holding the 25 mm cube, the real jaws stop at
# 0.120 rad and the simulated ones at 0.058 rad. Open angles are equal.
GRIPPER_REAL_RAD, GRIPPER_SIM_RAD = (.120, .200, 1.75), (.058, .200, 1.75)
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
        if (not isinstance(stamp_s, (int, float)) or not math.isfinite(stamp_s) or stamp_s < 0
                or (not self.receipt_age and stamp_s > (received_ns + MAX_CLOCK_LEAD_NS) / NS_PER_SECOND)):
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
        issue = self.cube.issue(now, self.cube_max_age_ns, receipt_age=self.receipt_age)
        if issue:
            return issue
        capture = self.cube.received if self.receipt_age else self.cube.stamp
        if self.origin is None or (capture < self.origin and not self.receipt_age):
            return "before_episode"
        detection = self.cube.value
        snapshot.detection = CubeDetection(detection.plane_xy_m, detection.yaw_rad,
                                           max(0, capture - self.origin) / NS_PER_SECOND)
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
            issue = joint.issue(now, JOINT_MAX_AGE_NS, receipt_age=self.receipt_age) if snapshot is None else None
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
                    if (self.cube is not None and self.cube.value is not None
                            and not self.cube.issue(now, self.cube_max_age_ns, receipt_age=self.receipt_age)):
                        self.origin = min(self.origin, self.cube.received if self.receipt_age else self.cube.stamp)
        target_issue = "missing" if target is None else None
        if target is not None and snapshot is None:
            target_issue = target.issue(now, MAX_TARGET_AGE_NS, receipt_age=self.receipt_age)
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


def run_stream(io, control, next_action, *, execute=False, duration=POLICY_TRIAL_S, limits=None,
               prepare=False, worktable_z_mm=None, applied_state=False, emit=print_record, clock=time.monotonic):
    """Map direct and SAC Actions to the same Week9 JointState targets.

    applied_state: use the applied target as the current pose for the policy input and the XYZ increment. The
    policy was trained without servo lag, and the measured joints of the real arm trail the target by about 0.2 s.
    """
    if limits is None:
        limits = np.asarray([control["joint_limits_rad"][name] for name in JOINT_NAMES]).T
    check = ready_path_checker(control, worktable_z_mm) if prepare else None
    move = prepare_deadline = ready_at = policy_started_at = sent = None

    def next_goal(joint, applied):
        nonlocal move, prepare_deadline, ready_at, policy_started_at, sent
        if prepare and policy_started_at is None:
            if prepare_deadline is None:
                move = ReadyMove(joint.value, check)
                emit(dict(phase="prepare_preview", hardware_output=False, **move.path))
                prepare_deadline = clock() + STARTUP_TIMEOUT_S
            now = clock()
            if now >= prepare_deadline:
                raise ValueError("prepare_input_timeout" if ready_at is not None else "ready_pose_timeout")
            feedback = ready_feedback(joint.value)
            reached = feedback["max_ready_error_rad"] <= READY_TOL_RAD
            if not execute and not reached:
                # A dry run cannot move the arm to a pose from which to infer.
                raise StopIteration
            if not reached:
                ready_at = None
            elif ready_at is None:
                ready_at = now
            if execute and (ready_at is None or applied is joint or min(joint.arrival, applied.arrival) <= ready_at
                            or np.max(np.abs(READY_RAD - applied.value)) > READY_TOL_RAD):
                goal = move.update(joint, applied)
                return goal, dict(phase="prepare", goal_rad=goal.tolist(), **feedback)
        if prepare and policy_started_at is not None and clock() - policy_started_at >= duration:
            raise StopIteration

        prior = np.clip(np.asarray(applied.value, dtype=float), *limits)  # Ticks can round past a joint limit.
        if sent is not None:
            # As in training: the target just sent. Its echo from Jetson can arrive one step late, which would drop
            # every second wrist and XYZ increment.
            prior = sent
        measured = np.asarray(joint.value, dtype=float)
        measured_xyz, _ = tcp_pose(measured)
        state, xyz = joint, measured_xyz
        if applied_state:
            state, xyz = replace(joint, value=prior), tcp_pose(prior)[0]
        elif control.get("xyz_reference") == "command":
            gripper = np.interp(measured[5], GRIPPER_REAL_RAD, GRIPPER_SIM_RAD)
            state = replace(joint, value=np.r_[measured[:5], gripper])
        action_at = clock()
        action = next_action(state, Sample(applied.stamp, applied.received_ns, prior))
        if action is None:
            if prepare and policy_started_at is None:
                return READY_RAD, dict(phase="prepare", **ready_feedback(measured))
            return None
        preview = preview_target(action, xyz, prior, limits, control, PERIOD_S,
                                 driver_rate_limit=False, hold_on_ik_rejection=True, check_min_z=False)
        goal = preview.targets_rad
        if goal is None:
            raise ValueError(preview.reason)
        if execute and control.get("xyz_reference") == "command":
            step = DRIVER_SPEED_LIMITS_RAD_S * PERIOD_S
            sent = prior + np.clip(goal - prior, -step, step)
        if policy_started_at is None:
            policy_started_at = action_at
        return goal, dict(phase="policy", action=np.asarray(action).tolist(), goal_rad=goal.tolist(),
                          measured_rad=measured.tolist(), applied_rad=prior.tolist(), tcp_xyz_m=measured_xyz.tolist(),
                          requested_tcp_xyz_m=preview.requested_tcp_xyz_m.tolist(),
                          goal_tcp_xyz_m=preview.solved_tcp_xyz_m.tolist(), ik_reason=preview.reason)

    result = run_targets(io, next_goal, execute=execute, duration=None if prepare else duration,
                         emit=emit, clock=clock)
    if prepare:
        result["policy_started"] = policy_started_at is not None
    emit(result)
    return result


def stream(args):
    if args.prepare and args.bundle is None:
        raise ValueError("--prepare requires --bundle")
    worktable_z_mm = load_worktable_z_mm() if args.prepare or args.execute else None
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from std_msgs.msg import String

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = rclpy.create_node("term_sensor36_policy_stream")
        io = RosJointControl(node, rclpy.spin_once, args.execute)
        if not 0. < args.duration <= POLICY_TRIAL_S:
            raise ValueError(f"stream duration must be in (0, {POLICY_TRIAL_S:g}] seconds")
        loop = None
        limits = None
        if args.actions is not None:
            rows = json.loads(args.actions.read_text(encoding="utf-8"))
            if not isinstance(rows, list) or not rows:
                raise ValueError("--actions requires a nonempty JSON array of 6D Actions")
            actions = iter([validate_action(row, 6) for row in rows])
            control = yaml.safe_load(DEFAULT_CONTROL.read_text(encoding="utf-8"))
        else:
            import torch

            torch.set_num_threads(1)
            loop = CandidateLoop(args.bundle, receipt_age=True)
            limits = loop.runner.limits
            control = loop.runner.config

        def next_action(joint, target):
            if loop is None:
                return next(actions)
            now = node.get_clock().now().nanoseconds
            if not loop.runner.policy.calls and (
                loop.cube is None or loop.cube.value is None
                or loop.cube.issue(now, loop.cube_max_age_ns, receipt_age=True)
            ):
                return None
            if args.prepare and loop.origin is None and joint.velocity is not None:
                loop.origin = now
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

        def emit(row):
            if loop is not None and row.get("phase") == "policy":
                row.update(loop.runner.policy.sensor36_cube_input())
            print_record(row)

        result = run_stream(io, control, next_action, execute=args.execute, duration=args.duration, limits=limits,
                            prepare=args.prepare, worktable_z_mm=worktable_z_mm,
                            applied_state=loop is not None and control.get("xyz_reference") != "command", emit=emit)
        return 0 if result["reason"] == "completed" and (
            not args.execute or (result["hold_confirmed"] and result.get("policy_started", True))) else 2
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
    online.add_argument("--execute", action="store_true", help="Enable torque and publish Week9 joint targets")
    online.add_argument("--prepare", action="store_true", help="Reach the official pose before starting SAC")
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
    except (OSError, ValueError, TypeError, KeyError, ImportError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
