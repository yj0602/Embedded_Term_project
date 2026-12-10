"""Preview or execute bounded diagnostic Actions without loading a policy."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np

from .action_mapping import action_steps, rate_limited_targets, validate_action
from .diagnostic_protocol import (
    ACK_TOL_RAD, COMMAND_TIMEOUT_S, DEFAULT_CONTROL, DRIVER_NAME, ENTRY_X_MIN_M, FEEDBACK_TIMEOUT_S, HEARTBEAT_PERIOD_S,
    HEARTBEAT_TOPIC, PERIOD_S, READY_LEAD_RAD, STATUS_TOPIC, STEP_RAD, TARGET_TOPIC, TRACK_TOL_RAD, Profile,
    WRIST_ROLL_INDEX, WRIST_ROLL_STEP_MAX_RAD, target_errors, validate_entry_goal, validate_goal, validate_pose,
)
from .real_robot_ik import preview_target, tcp_pose
from .record_robot_feedback import APPLIED_TARGET_TOPIC, JOINT_NAMES, JOINT_TOPIC, joint_message_record


DISCOVERY_TIMEOUT_S = 8.
STOP_CONFIRM_S = 1.
ENCODER_TICK_RAD = 2. * np.pi / 4096  # Week9 STS3215 configuration
READY_RAD = np.array([0., -.767, 1.515, 0., 0., .2])


def ready_path_checker(profile):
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

    def check(pose):
        tcp = validate_pose(pose, profile)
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
    points = [check(start)]
    steps = max(1, int(np.ceil(np.max(np.abs(READY_RAD - start)) / STEP_RAD)))
    # Sample both the endpoints and midpoints of the bounded joint path.
    for distance in np.arange(1, 2 * steps + 1) * (STEP_RAD / 2):
        points.append(check(start + np.clip(READY_RAD - start, -distance, distance)))
    return dict(start_tcp_xyz_m=points[0].tolist(), goal_tcp_xyz_m=points[-1].tolist(),
                min_tcp_z_m=float(min(point[2] for point in points)))


def ready_source(check, clock=time.monotonic):
    last_motion = position = None

    def next_goal(measured, applied):
        nonlocal last_motion, position
        measured, applied = np.asarray(measured), np.asarray(applied)
        now = clock()
        if position is None:
            ready_path(measured, check)
            position = measured.copy()
            last_motion = np.full(len(measured), now)
        check(measured)
        pending = np.abs(READY_RAD - measured) > TRACK_TOL_RAD
        if not np.any(pending) and np.max(np.abs(READY_RAD - applied)) <= ACK_TOL_RAD:
            return None
        progress = np.abs(READY_RAD - position) - np.abs(READY_RAD - measured) >= ENCODER_TICK_RAD * .99
        reset = progress | ~pending
        last_motion[reset] = now
        position[reset] = measured[reset]
        if np.any(pending & (now - last_motion >= COMMAND_TIMEOUT_S)):
            raise ValueError("ready_pose_tracking_stalled")
        # Leave half a tick for the driver's encoder rounding at the lead boundary.
        lead = READY_LEAD_RAD - ENCODER_TICK_RAD / 2
        error = READY_RAD - applied
        room = np.maximum(0., lead - np.sign(error) * (applied - measured))
        goal = applied + np.sign(error) * np.minimum(np.minimum(np.abs(error), STEP_RAD), room)
        for pose in (applied, (applied + goal) * .5, (measured + goal) * .5, goal):
            check(pose)
        return "ready_pose", goal

    return next_goal


def plan_action(kind, values, measured, prior, profile):
    measured, prior = np.asarray(measured, dtype=float), np.asarray(prior, dtype=float)
    if kind == "workspace_entry":
        xyz = validate_pose(measured, profile, entry_x_min=ENTRY_X_MIN_M)
        if xyz[0] >= profile.workspace[0, 0]:
            raise ValueError("workspace_entry_already_inside")
        clipped = np.clip(xyz, profile.workspace[:, 0], profile.workspace[:, 1])
        candidates = []
        for axis in range(3):
            for step in (-STEP_RAD, STEP_RAD):
                goal = prior.copy()
                goal[axis] = np.clip(prior[axis] + step, profile.low[axis], profile.high[axis])
                try:
                    tcp = validate_entry_goal(goal, measured, prior, profile)
                except ValueError:
                    continue
                candidates.append((np.linalg.norm(tcp - clipped), goal, tcp))
        if not candidates:
            raise ValueError("workspace_entry_no_safe_inward_step")
        _, goal, tcp = min(candidates, key=lambda item: item[0])
        return dict(test=kind, policy_action=None, joint_names=list(JOINT_NAMES), measured_rad=measured.tolist(),
                    prior_rad=prior.tolist(), joint_target_rad=goal.tolist(),
                    joint_delta_rad=(goal - prior).tolist(), start_tcp_xyz_m=xyz.tolist(),
                    requested_tcp_xyz_m=clipped.tolist(), candidate_tcp_xyz_m=tcp.tolist())
    validate_goal(prior, measured, prior, profile)
    if kind == "joint_ticks":
        name, ticks = values
        axis = JOINT_NAMES.index(name)
        limit = WRIST_ROLL_STEP_MAX_RAD if axis == WRIST_ROLL_INDEX else STEP_RAD
        if not 0 < abs(ticks) <= int(limit / ENCODER_TICK_RAD):
            raise ValueError(f"{name} requires a nonzero step within ±{int(limit / ENCODER_TICK_RAD)} ticks")
        goal = prior.copy()
        goal[axis] += ticks * ENCODER_TICK_RAD
        validate_goal(goal, measured, prior, profile)
        return dict(test=kind, joint=name, requested_ticks=ticks, measured_rad=measured.tolist(),
                    prior_rad=prior.tolist(), joint_target_rad=goal.tolist())
    gripper_range = profile.control["gripper_target_rad"]
    step_limit = STEP_RAD
    action = np.zeros(6)
    action[5] = np.interp(prior[5], gripper_range, [-1., 1.])
    if kind == "action":
        action = values
    elif kind == "xyz":
        action[:3] = values
    elif kind == "roll":
        action[3] = values
    elif kind == "roll_rad":
        step_limit = WRIST_ROLL_STEP_MAX_RAD
        if not np.isfinite(values) or abs(values) > step_limit:
            raise ValueError(f"Wrist Roll displacement must be within ±{step_limit} rad")
        _, steps = action_steps(profile.control, PERIOD_S)
        action[3] = values / steps[WRIST_ROLL_INDEX]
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
            axis, component = (WRIST_ROLL_INDEX, 3) if kind in ("roll", "roll_rad") else (3, 4)
            goal[axis] += action[component] * steps[axis]
        goal = np.clip(goal, profile.low, profile.high)
    goal = rate_limited_targets(prior, goal, np.full_like(prior, step_limit), uniform=True)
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


class RosDiagnostic:
    def __init__(self, node, spin_once, execute, *, policy_control=False, record_samples=False):
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Header, String
        from std_srvs.srv import SetBool

        self.node, self.spin_once = node, spin_once
        self.policy_control = policy_control
        self.joint_type, self.header_type = JointState, Header
        self.latest = {}
        self.samples = {JOINT_TOPIC: [], APPLIED_TARGET_TOPIC: []} if record_samples else None
        sensors = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(JointState, JOINT_TOPIC, lambda msg: self.receive_joint(msg, JOINT_TOPIC), sensors)
        if not (policy_control and execute):
            node.create_subscription(JointState, APPLIED_TARGET_TOPIC,
                                     lambda msg: self.receive_joint(msg, APPLIED_TARGET_TOPIC), 1)
        self.target_pub = self.heartbeat_pub = None
        if execute:
            topics = (TARGET_TOPIC, STATUS_TOPIC) if policy_control else (TARGET_TOPIC, STATUS_TOPIC, HEARTBEAT_TOPIC)
            for topic in topics:
                if node.resolve_topic_name(topic) != topic:
                    raise ValueError(f"Diagnostic topic cannot be remapped: {topic}")
            node.create_subscription(String, STATUS_TOPIC, self.receive_status, 1)
            self.target_pub = node.create_publisher(JointState, TARGET_TOPIC, 1)
            if not policy_control:
                self.heartbeat_pub = node.create_publisher(Header, HEARTBEAT_TOPIC, 1)
            self.torque_client = node.create_client(SetBool, "/robot/set_torque")
            self.torque_request = SetBool.Request

    def receive_joint(self, message, topic):
        record = joint_message_record(message, topic, self.node.get_clock().now().nanoseconds)
        self.cache_sample(topic, record["source_stamp_ns"], record["joint_position_rad"],
                          received_ns=record["received_ros_ns"], velocity=record["joint_velocity_rad_s"])

    def receive_status(self, message):
        try:
            status = json.loads(message.data)
            stamp = status["stamp_ns"]
        except (ValueError, KeyError, TypeError):
            return
        self.cache_sample(STATUS_TOPIC, stamp, status, received_ns=self.node.get_clock().now().nanoseconds)

    def cache_sample(self, topic, stamp, value, *, received_ns=0, velocity=None):
        saved = self.latest.get(topic)
        # Source stamps order samples from the same publisher. Local reception
        # time bounds how long we reuse each sample across unsynchronized hosts.
        if type(stamp) is int and stamp > 0 and (
                saved is None or stamp > saved.stamp or (stamp == saved.stamp and value is None)):
            source = None
            if self.policy_control and topic == JOINT_TOPIC:
                velocity, source = joint_velocity(value, velocity, stamp, None if saved is None else saved.value,
                                                  None if saved is None else saved.stamp)
            self.latest[topic] = Feedback(stamp, time.monotonic(), value, received_ns, velocity, source)
            if self.samples is not None and topic in self.samples:
                self.samples[topic].append(self.latest[topic])

    def read(self, topic):
        sample = self.latest.get(topic)
        if sample is None or sample.value is None or time.monotonic() - sample.arrival > FEEDBACK_TIMEOUT_S:
            return None
        return sample

    def spin(self, timeout=.02):
        self.spin_once(self.node, timeout_sec=timeout)

    def only_guarded_driver(self):
        endpoints = self.node.get_subscriptions_info_by_topic(TARGET_TOPIC)
        statuses = self.node.get_publishers_info_by_topic(STATUS_TOPIC)
        return ([e.node_name for e in endpoints] == [DRIVER_NAME] == [e.node_name for e in statuses]
                and self.target_pub.get_subscription_count() == 1)

    def heartbeat(self, ticket):
        message = self.header_type()
        message.frame_id = ticket
        self.heartbeat_pub.publish(message)

    def send_target(self, angles, ticket):
        message = self.joint_type()
        message.header.frame_id = ticket
        message.name = list(JOINT_NAMES)
        message.position = angles
        self.target_pub.publish(message)

    def request_stop(self):
        if self.torque_client.service_is_ready():
            self.torque_client.call_async(self.torque_request(data=False))


def wait_snapshot(io, execute, profile, clock, *, action_session=False, policy_control=False,
                  workspace_entry=False, ready_pose=False):
    deadline = clock() + DISCOVERY_TIMEOUT_S
    while clock() < deadline:
        io.spin()
        joint = io.read(JOINT_TOPIC)
        applied = None if execute and policy_control else io.read(APPLIED_TARGET_TOPIC)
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
        if bool(state.get("policy_control")) != policy_control:
            raise ValueError("PC and Jetson disagree on --policy-control mode")
        if bool(state.get("workspace_entry")) != workspace_entry:
            raise ValueError("PC and Jetson disagree on --workspace-entry mode")
        if bool(state.get("ready_pose")) != ready_pose:
            raise ValueError("PC and Jetson disagree on --ready-pose mode")
        if state.get("state") != "armed" or joint is None or (not policy_control and applied is None):
            continue
        if action_session and state.get("action_session") is not True:
            raise ValueError("Jetson driver requires --action-session")
        if state.get("session") and state.get("ticket"):
            return joint, applied, state
    raise ValueError("startup_timeout_waiting_for_feedback_or_armed_driver")


def await_stop(io, session, clock):
    until = clock() + STOP_CONFIRM_S
    while clock() < until:
        io.spin()
        status = io.read(STATUS_TOPIC)
        if status is not None and status.value.get("session") == session:
            if status.value.get("state") in ("disarmed", "stop_unconfirmed"):
                return status.value["state"] == "disarmed", status.value.get("reason")
    return False, "jetson_stop_status_unavailable"


def track_target(io, goal, ticket, sent_at, session, clock, result, *, action_session=False,
                 ticket_arrival=None, ready_pose=False):
    until = sent_at + COMMAND_TIMEOUT_S
    heartbeat_at = sent_at
    heartbeat_ticket = None
    settled = None
    while clock() < until:
        io.spin()
        now = clock()
        if now >= until:
            break
        joint, applied, status = [io.read(topic) for topic in (JOINT_TOPIC, APPLIED_TARGET_TOPIC, STATUS_TOPIC)]
        if (ticket_arrival is not None and status is not None and status.value.get("session") == session
                and status.value.get("state") == "disarmed" and status.value.get("reason") == "command_timeout"):
            break
        if (ready_pose and status is not None and status.value.get("session") == session
                and status.value.get("state") not in ("armed", "active") and status.value.get("reason")):
            raise ValueError(status.value["reason"])
        if joint is None or applied is None or status is None:
            raise ValueError("feedback_or_communication_lost")
        if (status.value.get("state") not in ("armed", "active")
                or status.value.get("session") != session):
            raise ValueError("guarded_driver_unavailable_or_stopped")
        acknowledged = status.value.get("accepted_ticket") == ticket
        if acknowledged and ticket_arrival is not None and "publish_to_ack_ms" not in result:
            observed_ms = (status.arrival - sent_at) * 1000.
            ticket_ms = status.value.get("ticket_to_accept_ms")
            bound_ms = None if ticket_ms is None else ticket_ms - (sent_at - ticket_arrival) * 1000.
            result.update(accepted_ros_ns=status.value.get("accepted_ros_ns"),
                          publish_to_ack_ms=observed_ms,
                          publish_to_accept_upper_ms=min(observed_ms, bound_ms)
                          if bound_ms is not None and bound_ms >= 0. else observed_ms)
        next_ticket = status.value.get("ticket")
        if acknowledged and min(joint.arrival, applied.arrival) > sent_at:
            write_error, tracking_error = target_errors(goal, joint.value, applied.value)
            movement = abs(joint.value[WRIST_ROLL_INDEX] - result["measured_rad"][WRIST_ROLL_INDEX])
            result.update(
                last_measured_rad=list(joint.value), last_transmitted_rad=list(applied.value),
                max_write_error_rad=float(np.max(write_error)),
                max_tracking_error_rad=float(np.max(tracking_error)),
                wrist_roll_peak_movement_rad=float(max(result.get("wrist_roll_peak_movement_rad", 0.), movement)),
            )
            ready = not action_session or (
                status.value.get("ready_for_target") is True and next_ticket and next_ticket != heartbeat_ticket
            )
            if ready and np.max(write_error) <= ACK_TOL_RAD and (
                ready_pose or np.max(tracking_error) <= TRACK_TOL_RAD
            ):
                settled = joint, applied, status.value
                if ticket_arrival is None:
                    return settled
        if now >= heartbeat_at and acknowledged and next_ticket and next_ticket != heartbeat_ticket:
            io.heartbeat(next_ticket)
            heartbeat_ticket = next_ticket
            heartbeat_at = now + HEARTBEAT_PERIOD_S
    if settled is not None:
        return settled
    raise ValueError("command_timeout_without_settled_feedback")


def run_once(io, kind, values, profile, *, execute=False, clock=time.monotonic, measure=False):
    result = dict(mode="diagnostic", status="blocked", hardware_output=False)
    session = None
    try:
        joint, applied, state = wait_snapshot(io, execute, profile, clock)
        if execute:
            session = state["session"]
        result.update(plan_action(kind, values, joint.value, joint.value if applied is None else applied.value, profile))
        result["prior_source"] = "measured_preview" if applied is None else "transmitted_target"
        if not execute:
            result["status"] = "dry_run"
            return result
        goal = np.asarray(result["joint_target_rad"])
        if np.max(np.abs(goal - result["prior_rad"])) < 1e-9:
            raise ValueError("zero_displacement")
        status = io.read(STATUS_TOPIC) if measure else None
        if measure and status is None:
            raise ValueError("driver_status_timeout")
        ticket_arrival = status.arrival if status is not None else None
        sent_at = clock()
        if measure:
            result["publish_monotonic_s"] = sent_at
            result["publish_pc_ros_ns"] = io.node.get_clock().now().nanoseconds
        result["hardware_output"] = True
        ticket = state["ticket"]
        io.send_target(goal.tolist(), ticket)
        joint, _, _ = track_target(io, goal, ticket, sent_at, session, clock, result, ticket_arrival=ticket_arrival)
        result["measured_after_rad"] = joint.value
        result["status"] = "settled"
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        result["reason"] = str(exc)
    finally:
        if session is not None:
            if not result["hardware_output"]:
                io.request_stop()
            confirmed, reason = await_stop(io, session, clock)
            result.update(torque_off_confirmed=confirmed, stop_reason=reason)
            if not confirmed:
                result["status"] = "stop_unconfirmed"
    return result


def write_measurement_csv(output, values, result, samples):
    name, ticks = values
    axis = JOINT_NAMES.index(name)
    sent_at = result.get("publish_monotonic_s")
    accepted_ns = result.get("accepted_ros_ns")
    summary = dict(joint=name, requested_ticks=ticks, status=result["status"],
                   reason=result.get("reason"), torque_off_confirmed=result.get("torque_off_confirmed"),
                   publish_pc_ros_ns=result.get("publish_pc_ros_ns"), accepted_jetson_ros_ns=accepted_ns,
                   publish_to_ack_ms=result.get("publish_to_ack_ms"),
                   publish_to_accept_upper_ms=result.get("publish_to_accept_upper_ms"),
                   responded=None, accept_to_motion_sample_ms=None,
                   publish_to_motion_sample_upper_ms=None, first_target_ms=None, settled_ms=None,
                   peak_speed_rad_s=None, peak_tracking_error_rad=None, sent_target_ticks=None)
    trace = []
    if sent_at is not None:
        summary["responded"] = False
        baseline = result["measured_rad"][axis]
        goal = result["joint_target_rad"][axis]
        writes = iter(samples[APPLIED_TARGET_TOPIC])
        next_write, applied = next(writes, None), None
        previous = None
        at_goal_count = 0
        for sample in samples[JOINT_TOPIC]:
            if sample.value is None:
                continue
            if sample.arrival < sent_at or (accepted_ns is not None and sample.stamp < accepted_ns):
                previous = sample
                continue
            while next_write is not None and next_write.stamp <= sample.stamp:
                applied, next_write = next_write, next(writes, None)
            if applied is None or applied.value is None or sample.stamp - applied.stamp > FEEDBACK_TIMEOUT_S * 1e9:
                continue
            angle, command = sample.value[axis], applied.value[axis]
            displacement = round((angle - baseline) / ENCODER_TICK_RAD)
            tracking = command - angle
            elapsed_ms = None if accepted_ns is None else (sample.stamp - accepted_ns) / 1e6
            speed = None if previous is None else (angle - previous.value[axis]) * 1e9 / (sample.stamp - previous.stamp)
            previous = sample
            if not summary["responded"] and displacement * ticks > 0:
                summary["responded"] = True
                summary["accept_to_motion_sample_ms"] = elapsed_ms
                upper_ms = summary["publish_to_accept_upper_ms"]
                if upper_ms is not None and elapsed_ms is not None:
                    summary["publish_to_motion_sample_upper_ms"] = upper_ms + elapsed_ms
            if speed is not None:
                summary["peak_speed_rad_s"] = max(abs(speed), summary["peak_speed_rad_s"] or 0.)
            summary["peak_tracking_error_rad"] = max(abs(tracking), summary["peak_tracking_error_rad"] or 0.)
            goal_written = round((goal - command) / ENCODER_TICK_RAD) == 0
            if goal_written:
                summary["sent_target_ticks"] = round((command - result["prior_rad"][axis]) / ENCODER_TICK_RAD)
            at_goal = summary["responded"] and goal_written and round(tracking / ENCODER_TICK_RAD) == 0
            at_goal_count = at_goal_count + 1 if at_goal else 0
            if at_goal and summary["first_target_ms"] is None:
                summary["first_target_ms"] = elapsed_ms
            if at_goal_count == 3 and summary["settled_ms"] is None:
                summary["settled_ms"] = elapsed_ms
            trace.append(dict(event="sample", jetson_sample_ns=sample.stamp, accept_to_sample_ms=elapsed_ms,
                              measured_rad=angle, applied_rad=command, goal_rad=goal, delta_ticks=displacement,
                              tracking_error_rad=tracking, measured_speed_rad_s=speed))
    fields = ["event", *summary, "jetson_sample_ns", "accept_to_sample_ms", "measured_rad", "applied_rad",
              "goal_rad", "delta_ticks", "tracking_error_rad", "measured_speed_rad_s"]
    writer = csv.DictWriter(output, fields)
    writer.writeheader()
    for row in trace:
        writer.writerow(dict(joint=name, requested_ticks=ticks, **row))
    writer.writerow(dict(event="summary", **summary))


def print_step(row):
    print(json.dumps(row, allow_nan=False), flush=True)


def run_sequence(io, next_action, profile, *, emit=print_step, clock=time.monotonic, workspace_entry=False,
                 ready_pose=False):
    """Get (kind, values) from the latest measured/applied joints until the source returns None."""
    session = None
    row = None
    summary = dict(status="blocked", steps_completed=0, hardware_output=False)
    try:
        joint, applied, state = wait_snapshot(io, True, profile, clock, action_session=True,
                                             workspace_entry=workspace_entry, ready_pose=ready_pose)
        session = state["session"]
        while (item := next_action(joint.value, applied.value)) is not None:
            if ready_pose:
                _, goal = item
                validate_goal(goal, joint.value, applied.value, profile, ready_pose=True)
                plan = dict(policy_action=None, joint_target_rad=goal,
                            start_tcp_xyz_m=tcp_pose(joint.value)[0].tolist())
            else:
                plan = plan_action(*item, joint.value, applied.value, profile)
            goal = np.asarray(plan["joint_target_rad"])
            row = dict(step=summary["steps_completed"] + 1, action=plan["policy_action"],
                       joint_target_rad=goal.tolist(), measured_rad=list(joint.value),
                       tcp_xyz_m=plan["start_tcp_xyz_m"])
            sent_at = clock()
            summary["hardware_output"] = True
            prior = applied.value
            io.send_target(goal.tolist(), state["ticket"])
            joint, applied, state = track_target(io, goal, state["ticket"], sent_at, session, clock, row.copy(),
                                                 action_session=True, ready_pose=ready_pose)
            tcp, _ = tcp_pose(joint.value)
            emit(dict(row, measured_rad=list(joint.value), tcp_xyz_m=tcp.tolist(),
                      applied_rad=list(applied.value),
                      tracking_error_rad=(np.asarray(applied.value) - joint.value).tolist(),
                      encoder_target_changed=not np.array_equal(prior, applied.value)))
            row = None
            summary["steps_completed"] += 1
        if ready_pose:
            summary["measured_rad"] = list(joint.value)
            summary["max_ready_error_rad"] = float(np.max(np.abs(READY_RAD - joint.value)))
        summary["status"] = "settled"
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        summary["reason"] = str(exc)
        if row is not None:
            sample = io.read(JOINT_TOPIC)
            applied = io.read(APPLIED_TARGET_TOPIC)
            if sample is not None:
                tcp, _ = tcp_pose(sample.value)
                row.update(measured_rad=list(sample.value), tcp_xyz_m=tcp.tolist())
                if applied is not None:
                    row.update(applied_rad=list(applied.value),
                               tracking_error_rad=(np.asarray(applied.value) - sample.value).tolist())
            emit(dict(row, reason=str(exc)))
    finally:
        if session is not None:
            state = io.read(STATUS_TOPIC)
            if (not ready_pose or state is None or state.value.get("session") != session
                    or state.value.get("state") != "disarmed"):
                io.request_stop()
            confirmed, reason = await_stop(io, session, clock)
            summary.update(torque_off_confirmed=confirmed, stop_reason=reason)
            if not confirmed:
                summary["status"] = "stop_unconfirmed"
    return summary


def load_sequence(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Action sequence needs a nonempty JSON array")
    actions = []
    for row in rows:
        if isinstance(row, dict) and len(row) == 1:
            kind, value = next(iter(row.items()))
            if kind == "xyz":
                value = validate_action(value, 3)
            elif kind in ("roll", "flex"):
                value = float(validate_action([value], 1)[0])
            elif kind == "roll_rad":
                value = float(validate_action([value / WRIST_ROLL_STEP_MAX_RAD], 1)[0]) * WRIST_ROLL_STEP_MAX_RAD
            elif kind != "gripper" or value not in ("open", "close"):
                raise ValueError("Use xyz, roll, roll_rad, flex or gripper for an individual axis")
        else:
            kind, value = "action", validate_action(row, 6)
        actions.append((kind, value))
    return actions


def preview_sequence(actions, measured, prior, profile):
    for step, (kind, values) in enumerate(actions, 1):
        row = plan_action(kind, values, measured, prior, profile)
        print_step(dict(step=step, action=row["policy_action"], joint_target_rad=row["joint_target_rad"],
                        measured_rad=row["measured_rad"], tcp_xyz_m=row["start_tcp_xyz_m"]))
    return dict(status="dry_run", hardware_output=False, previews=len(actions), pose_advanced=False)


def run_live(args, kind, values, profile, measurement_csv=None):
    import rclpy
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=[])
    node = None
    try:
        node = rclpy.create_node("term_robot_action_diagnostic")
        io = RosDiagnostic(node, rclpy.spin_once, args.execute, record_samples=measurement_csv is not None)
        if kind == "ready_pose":
            check = ready_path_checker(profile)
            if args.execute:
                return run_sequence(io, ready_source(check), profile, ready_pose=True)
            joint, _, _ = wait_snapshot(io, False, profile, time.monotonic)
            return dict(status="dry_run", hardware_output=False, goal_rad=READY_RAD.tolist(),
                        **ready_path(joint.value, check))
        if kind == "workspace_entry" and args.execute:
            def next_entry(joint, _prior):
                tcp = validate_pose(joint, profile, entry_x_min=ENTRY_X_MIN_M)
                return None if tcp[0] >= profile.workspace[0, 0] else (kind, values)

            return run_sequence(io, next_entry, profile, workspace_entry=True)
        if kind == "action_sequence":
            if args.execute:
                actions = iter(values)
                return run_sequence(io, lambda _joint, _prior: next(actions, None), profile)
            joint, applied, _ = wait_snapshot(io, False, profile, time.monotonic)
            return preview_sequence(values, joint.value, joint.value if applied is None else applied.value, profile)
        result = run_once(io, kind, values, profile, execute=args.execute, measure=measurement_csv is not None)
        if measurement_csv is not None:
            write_measurement_csv(measurement_csv, values, result, io.samples)
        return result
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
    parser.add_argument("--execute", action="store_true", help="Approve movement on the guarded Jetson driver")
    parser.add_argument("--csv", type=Path, help="New CSV file for a live joint tick measurement")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--action", type=float, nargs=6, metavar="A", help="Normalized XYZ, roll, flex, gripper target")
    action.add_argument("--action-sequence", type=Path, help="JSON list of actions for one guarded session")
    action.add_argument("--xyz", type=float, nargs=3, metavar="A", help="Move the TCP with wrist and gripper held")
    action.add_argument("--wrist-roll", dest="roll", type=float, metavar="A", help="Move only the wrist-roll joint")
    action.add_argument("--wrist-roll-rad", dest="roll_rad", type=float, metavar="RAD",
                        help=f"Request only Wrist Roll displacement in radians, up to ±{WRIST_ROLL_STEP_MAX_RAD}")
    action.add_argument("--wrist-flex", dest="flex", type=float, metavar="A", help="Move only the wrist-flex joint")
    action.add_argument("--gripper", choices=("open", "close"), help="Take a small step toward the selected gripper limit")
    action.add_argument("--joint-ticks", nargs=2, metavar=("JOINT", "TICKS"),
                        help="Move one joint by signed encoder ticks within the diagnostic step limit")
    action.add_argument("--workspace-entry", action="store_const", const=True,
                        help="Move inward from just below the workspace X minimum, with wrist and gripper held")
    action.add_argument("--ready-pose", action="store_const", const=True,
                        help="Move to the official SAC start pose using the guarded action session")
    args = parser.parse_args()
    if args.execute and not args.live:
        parser.error("--execute requires --live and the guarded Jetson driver")
    if args.csv is not None and not (args.live and args.joint_ticks):
        parser.error("--csv requires --live --joint-ticks")
    kind, values = next((name, getattr(args, name)) for name in
                        ("action", "action_sequence", "xyz", "roll", "roll_rad", "flex", "gripper", "workspace_entry",
                         "joint_ticks", "ready_pose")
                        if getattr(args, name) is not None)
    try:
        profile = Profile.load(args.control)
        if kind == "action_sequence":
            values = load_sequence(values)
        if kind == "joint_ticks":
            values = values[0], int(values[1])
            if values[0] not in JOINT_NAMES:
                raise ValueError(f"Unknown joint: {values[0]}")
        if args.csv is not None:
            with args.csv.open("x", encoding="utf-8", newline="") as measurement_csv:
                result = run_live(args, kind, values, profile, measurement_csv)
        elif args.live:
            result = run_live(args, kind, values, profile)
        elif kind == "action_sequence":
            result = preview_sequence(values, args.joint_rad, args.joint_rad, profile)
        elif kind == "ready_pose":
            result = dict(status="dry_run", hardware_output=False, goal_rad=READY_RAD.tolist(),
                          **ready_path(args.joint_rad, ready_path_checker(profile)))
        else:
            result = plan_action(kind, values, args.joint_rad, args.joint_rad, profile)
            result.update(mode="diagnostic", status="dry_run", hardware_output=False, prior_source="supplied_pose")
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))
    return 0 if result["status"] in ("dry_run", "settled") else 2


if __name__ == "__main__":
    raise SystemExit(main())
