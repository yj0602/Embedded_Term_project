"""Run Sensor36 on live ROS 2 feedback or replay JSONL on the same 40 ms schedule."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

from mujoco import mju_mat2Quat
import numpy as np

from perception.policy_adapter import record_to_cube_detection

from .observation import CubeDetection
from .policy_adapter import PolicyRobotDryRun
from .real_robot_feedback import FeedbackFrame, MAX_CLOCK_LEAD_NS, NS_PER_SECOND, positive_ns, read_jsonl, vector
from .real_robot_ik import tcp_pose
from .record_robot_feedback import (
    APPLIED_TARGET_TOPIC, JOINT_NAMES, JOINT_TOPIC, MAX_TARGET_AGE_NS, joint_message_record, ordered_values,
)


PERIOD_S = .04
PERIOD_NS = round(PERIOD_S * NS_PER_SECOND)
JOINT_MAX_AGE_NS = 200_000_000
VELOCITY_MAX_GAP_NS = 150_000_000
CUBE_TOPIC = "/pickplace/cube"
CANDIDATE_TOPIC = "/pickplace/policy_candidate"


@dataclass(frozen=True)
class Sample:
    stamp: int
    received: int
    value: object

    def age_ms(self, now):
        return (now - self.stamp) / 1e6

    def issue(self, now, limit_ns):
        if self.stamp > now or self.received > now:
            return "future"
        if now - self.stamp > limit_ns:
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

    def __init__(self, bundle, *, assume_stationary_hold=False):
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
        if stamp is None or received is None or stamp - received > MAX_CLOCK_LEAD_NS:
            return
        if record.get("topic") == APPLIED_TARGET_TOPIC:
            target = self._joint_vector(record, "joint_position_rad")
            self._set_target(stamp, received, target)
        if record.get("topic") != JOINT_TOPIC:
            return
        if self.joint is not None and stamp <= self.joint.stamp:
            return
        position = self._joint_vector(record, "joint_position_rad")
        self.velocity = self._joint_vector(record, "joint_velocity_rad_s")
        self.velocity_source = "driver" if self.velocity is not None else None
        if self.velocity is None and self.joint is not None and self.joint.value is not None and position is not None:
            elapsed_ns = stamp - self.joint.stamp
            if 5_000_000 <= elapsed_ns <= VELOCITY_MAX_GAP_NS:
                self.velocity = (position - self.joint.value) * (NS_PER_SECOND / elapsed_ns)
                self.velocity_source = "position_difference"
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

    def tick(self, now, steady, *, mode):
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
        if self.joint is None:
            issues.append("joint_feedback_missing")
        else:
            issue = self.joint.issue(now, JOINT_MAX_AGE_NS)
            if issue:
                issues.append(f"joint_feedback_{issue}")
            elif self.joint.value is None:
                issues.append("invalid_joint_position_or_names")
            elif self.velocity is None or not np.isfinite(self.velocity).all():
                issues.append("joint_velocity_unavailable")
            else:
                q = self.joint.value
                xyz, rotation = tcp_pose(q)
                wxyz = np.zeros(4)
                mju_mat2Quat(wxyz, rotation.ravel())
                quaternion = wxyz[[1, 2, 3, 0]]
                if self.origin is None:
                    self.origin = self.joint.stamp
                    if self.cube is not None and self.cube.value is not None and not self.cube.issue(now, self.cube_max_age_ns):
                        self.origin = min(self.origin, self.cube.stamp)
        target_issue = "missing" if self.target is None else self.target.issue(now, MAX_TARGET_AGE_NS)
        if target_issue is None and self.target.value is None:
            target_issue = "invalid"
        if target_issue in ("stale", "future"):
            issues.append(f"applied_target_{target_issue}")
        prior = self.target if target_issue is None else None
        vision_status = self._update_vision(now)
        elapsed = None if self.origin is None else (now - self.origin) / NS_PER_SECOND
        frame = FeedbackFrame(
            stamp_ns=None if self.joint is None else self.joint.stamp,
            received_ros_ns=now, time_s=elapsed, position=q,
            velocity=self.velocity if q is not None else None,
            velocity_source=self.velocity_source, last_target=None if prior is None else prior.value,
            last_target_stamp_ns=None if prior is None else prior.stamp,
            pose_stamp_ns=None if xyz is None else self.joint.stamp, tcp_xyz_m=xyz,
            quaternion_xyzw=quaternion, issues=tuple(issues),
        )
        skipped_periods = int(self.policy_tick_skipped)
        if interval is not None:
            skipped_periods += max(0, round(interval / (PERIOD_S * 1000)) - 1)
        if skipped_periods:
            self.runner.policy.advance_sensor_time(PERIOD_S * skipped_periods)
        result = self.runner.preview(frame)
        self.policy_tick_skipped = not result["policy_called"]
        return dict(
            **{key: value for key, value in result.items() if key != "mode"},
            mode=mode, ros_stamp_ns=now, control_interval_ms=interval,
            skipped_policy_periods=skipped_periods,
            control_work_ms=(time.perf_counter() - started) * 1000,
            joint_age_ms=None if self.joint is None else self.joint.age_ms(now),
            joint_transit_ms=None if self.joint is None else self.joint.age_ms(self.joint.received),
            target_age_ms=None if self.target is None else self.target.age_ms(now),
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
    for mode in (ros, offline):
        mode.add_argument("--bundle", type=Path, required=True)
        mode.add_argument("--assume-stationary-hold", action="store_true",
                          help="Use a labeled stationary pose as prior when a sent target is unavailable")
    ros.add_argument("--duration", type=float, default=30., help="Wall-clock run length in seconds")
    ros.add_argument("--publish-candidates", action="store_true", help=f"Publish JSON on {CANDIDATE_TOPIC}")
    offline.add_argument("--feedback", type=Path, required=True)
    offline.add_argument("--vision", type=Path)
    args = parser.parse_args()

    import torch

    torch.set_num_threads(1)
    try:
        loop = CandidateLoop(args.bundle, assume_stationary_hold=args.assume_stationary_hold)
        if args.mode == "live":
            if not math.isfinite(args.duration) or args.duration <= 0:
                parser.error("--duration must be finite and positive")
            live(loop, duration=args.duration, publish_candidates=args.publish_candidates)
            return 0
        vision = []
        if args.vision:
            with args.vision.open(encoding="utf-8") as stream:
                vision = list(read_jsonl(stream))
        candidates = 0
        with args.feedback.open(encoding="utf-8") as stream:
            for row in replay(loop, read_jsonl(stream), vision):
                print_record(row)
                candidates += row["status"] == "candidate"
        return 0 if candidates else 2
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
