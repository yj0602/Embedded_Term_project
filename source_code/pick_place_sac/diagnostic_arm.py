"""Jetson-local watchdog for a diagnostic instance of the course ArmIoNode."""

import json
import time
from uuid import uuid4

import numpy as np

from .action_mapping import action_steps, rate_limited_targets
from .diagnostic_protocol import (
    ACK_TOL_RAD, ARM_TIMEOUT_S, COMMAND_TIMEOUT_S, FEEDBACK_TIMEOUT_S, HEARTBEAT_TIMEOUT_S, TICKET_TIMEOUT_S,
    ENTRY_X_MIN_M, PERIOD_S, POLICY_TRIAL_S, READY_LEAD_RAD, TRACK_TOL_RAD,
    HEARTBEAT_TOPIC, STATUS_TOPIC, TARGET_TOPIC, target_errors, validate_entry_goal, validate_goal,
    validate_policy_goal, validate_pose,
)
from .real_robot_ik import ARM_TARGET_LEAD_RAD, tcp_pose
from .record_robot_feedback import JOINT_NAMES


class DiagnosticArmMixin:
    """Reuse the course driver while guarding its diagnostic-only input."""

    def __init__(self, bus, config, *, profile, action_session=False, policy_control=False, workspace_entry=False,
                 ready_pose=False):
        from rclpy.clock import Clock, ClockType
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Header, String

        if tuple(config.joint_names) != JOINT_NAMES:
            raise ValueError("Unexpected installed driver joint order")
        super().__init__(bus, config)
        self.destroy_timer(self._control_timer)
        steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self._control_timer = self.create_timer(1. / config.control_hz, self._control_step, clock=steady_clock)
        self._diag_profile = profile
        self._diag_action_session = action_session
        self._policy_control = policy_control
        self._workspace_entry = workspace_entry
        self._ready_pose = ready_pose
        self._entry_x_floor = self._entry_z_floor = None
        if policy_control:
            self._encoder_tick = 2. * np.pi / config.ticks_per_rev
            speed = np.array([config.max_vel_rad_s[name] for name in JOINT_NAMES])
            travel = speed * (1. / config.publish_hz + 1. / config.control_hz)
            self._tracking_lag = travel + self._encoder_tick
            _, steps = action_steps(profile.control, PERIOD_S)
            self._arm_target_lead = np.minimum.reduce((travel[:3], steps[:3], ARM_TARGET_LEAD_RAD))
        if policy_control or workspace_entry or ready_pose:
            bus.check_target = self._check_driver_target
        self._diag_armed_at = None
        self._diag_session = None
        self._diag_tickets = {}
        self._diag_heartbeat = None
        self._diag_command_at = None
        self._diag_accepted_ticket = None
        self._diag_accepted_ros_ns = self._diag_ticket_to_accept_ms = None
        self._diag_state, self._diag_reason = "stop_unconfirmed", "startup"
        self._diag_string = String
        topics = (STATUS_TOPIC, TARGET_TOPIC) if policy_control else (STATUS_TOPIC, TARGET_TOPIC, HEARTBEAT_TOPIC)
        for topic in topics:
            if self.resolve_topic_name(topic) != topic:
                raise ValueError(f"Diagnostic topic cannot be remapped: {topic}")
        self._diag_status = self.create_publisher(String, STATUS_TOPIC, 1)
        if not policy_control:
            self.create_subscription(Header, HEARTBEAT_TOPIC, self._on_diagnostic_heartbeat, 1)
        self.create_subscription(JointState, TARGET_TOPIC, self._on_diagnostic_target, 1)
        self._verify_stop("startup")

    def _on_target(self, _message):
        """The stock /joint_targets subscriber stays inert in diagnostic mode."""

    def _verify_stop(self, reason):
        try:
            self._bus.verify_torque_off()
        except Exception as exc:
            self._diag_state, self._diag_reason = "stop_unconfirmed", f"{reason}: {exc}"
            self.get_logger().error(self._diag_reason)
        else:
            self._diag_state, self._diag_reason = "disarmed", reason

    def _stop_diagnostic(self, reason):
        # Clear the course driver's motion state before attempting serial I/O.
        self._torque_enabled = False
        self._moving_to_target = False
        self._commanded = None
        self._targets.clear()
        self._diag_tickets.clear()
        self._diag_state, self._diag_reason = "stop_unconfirmed", reason
        try:
            self._bus.disable_torque()
        except Exception as exc:
            self._diag_reason = f"{reason}: {exc}"
            self.get_logger().error(self._diag_reason)
        self._verify_stop(self._diag_reason)

    def _read_fresh(self, now):
        stamp = self._bus.last_read_s
        return stamp is not None and 0. <= now - stamp <= FEEDBACK_TIMEOUT_S

    def _on_set_torque(self, request, response):
        if not request.data:
            self._stop_diagnostic("manual_stop")
            response.success = self._diag_state == "disarmed"
            response.message = self._diag_reason
            return response
        now = time.monotonic()
        if self._diag_state != "disarmed" or not self._read_fresh(now):
            response.success = False
            response.message = "Diagnostic arming requires confirmed torque OFF and fresh joint feedback"
            return response
        try:
            tcp = validate_pose(self._measured, self._diag_profile,
                                entry_x_min=ENTRY_X_MIN_M if self._workspace_entry else None)
            if self._workspace_entry and tcp[0] >= self._diag_profile.workspace[0, 0]:
                raise ValueError("workspace_entry_already_inside")
        except ValueError as exc:
            response.success = False
            response.message = str(exc)
            return response
        response = super()._on_set_torque(request, response)
        if not response.success:
            self._stop_diagnostic("torque_enable_failed")
            return response
        if self._workspace_entry:
            try:
                tcp = validate_pose(self._measured, self._diag_profile, entry_x_min=ENTRY_X_MIN_M)
            except ValueError as exc:
                self._stop_diagnostic(str(exc))
                response.success, response.message = False, str(exc)
                return response
            self._entry_x_floor = min(tcp[0], self._diag_profile.workspace[0, 0])
            self._entry_z_floor = tcp[2]
        self._diag_armed_at = time.monotonic()
        self._diag_session = uuid4().hex
        self._diag_tickets.clear()
        self._diag_heartbeat = self._diag_command_at = None
        self._diag_accepted_ticket = None
        self._diag_accepted_ros_ns = self._diag_ticket_to_accept_ms = None
        self._tracking_stamp = None
        self._last_tracking_error = np.zeros(len(JOINT_NAMES))
        self._growth_from = self._last_tracking_error.copy()
        self._growing_since = np.full(len(JOINT_NAMES), np.inf)
        self._lagging_since = self._growing_since.copy()
        if self._policy_control:
            self._arm_stalled_since = self._growing_since[:3].copy()
            self._arm_tracking_position = np.asarray(self._measured, dtype=float)[:3].copy()
        self._diag_state, self._diag_reason = "armed", ""
        return response

    def _heartbeat_fresh(self, now):
        return self._diag_heartbeat is not None and 0. <= now - self._diag_heartbeat <= HEARTBEAT_TIMEOUT_S

    def _consume_ticket(self, ticket, now):
        issued_at = self._diag_tickets.pop(ticket, None)
        if issued_at is not None and self._policy_control:
            issued_at = issued_at[0]
        return issued_at is not None and now - issued_at < TICKET_TIMEOUT_S

    def _on_diagnostic_heartbeat(self, message):
        if self._policy_control or self._diag_state != "active":
            return
        now = time.monotonic()
        fault = self._fault(now)
        if fault:
            self._stop_diagnostic(fault)
        elif self._consume_ticket(message.frame_id, now):
            self._diag_heartbeat = now

    def _fault(self, now):
        if not self._read_fresh(now):
            return "joint_feedback_timeout"
        try:
            tcp = validate_pose(self._measured, self._diag_profile, entry_x_min=self._entry_x_floor)
            if self._workspace_entry and tcp[2] < self._entry_z_floor - 1e-10:
                return "workspace_entry_descends"
            if self._workspace_entry and tcp[0] >= self._diag_profile.workspace[0, 0]:
                self._entry_x_floor = self._diag_profile.workspace[0, 0]
        except ValueError as exc:
            return str(exc)
        if self._bus.write_failed:
            return "serial_write_failed"
        if self._diag_heartbeat is not None and not self._heartbeat_fresh(now):
            return "heartbeat_timeout"
        if self._policy_control and self._diag_command_at is not None:
            if now - self._diag_command_at >= POLICY_TRIAL_S:
                return "policy_trial_timeout"
            return self._tracking_fault()
        if self._diag_command_at is not None and now - self._diag_command_at >= COMMAND_TIMEOUT_S:
            return "command_timeout"
        if now - self._diag_armed_at >= ARM_TIMEOUT_S:
            return "arming_timeout"
        return None

    def _tracking_fault(self):
        stamp = self._bus.last_read_s
        if stamp == self._tracking_stamp:
            return None
        self._tracking_stamp = stamp
        applied = np.asarray(self._bus._sent_positions(self._commanded))
        signed_error = applied - self._measured
        error = np.abs(signed_error)
        excessive = error > self._tracking_lag
        self._lagging_since = np.where(excessive, np.minimum(stamp, self._lagging_since), np.inf)
        reset = ~excessive | (error < self._last_tracking_error - self._encoder_tick)
        start = reset | ~np.isfinite(self._growing_since)
        self._growth_from = np.where(start, error, self._growth_from)
        self._growing_since = np.where(excessive, np.where(start, stamp, self._growing_since), np.inf)
        self._last_tracking_error = error
        if np.any((stamp - self._growing_since >= FEEDBACK_TIMEOUT_S)
                  & (error - self._growth_from > self._encoder_tick)):
            return "policy_tracking_error_growing"
        # The closing gripper can have a steady residual while holding a cube.
        stalled = stamp - self._lagging_since >= COMMAND_TIMEOUT_S
        if np.any(stalled[:-1]) or (stalled[-1] and signed_error[-1] > 0):
            return "policy_tracking_error_persistent"
        # A capped XYZ goal can stay below the growing-error limit even when the arm is stuck.
        arm_position = np.asarray(self._measured)[:3]
        pending = error[:3] > TRACK_TOL_RAD
        progress = np.abs(applied[:3] - self._arm_tracking_position) - error[:3] > self._encoder_tick
        restart = ~pending | progress | ~np.isfinite(self._arm_stalled_since)
        self._arm_tracking_position = np.where(restart, arm_position, self._arm_tracking_position)
        self._arm_stalled_since = np.where(pending, np.where(restart, stamp, self._arm_stalled_since), np.inf)
        if np.any(stamp - self._arm_stalled_since >= COMMAND_TIMEOUT_S):
            return "policy_tracking_error_persistent"
        return None

    def _check_driver_target(self, raw, sent):
        if self._workspace_entry:
            previous = self._commanded
            previous_sent = self._bus._sent_positions(previous)
            # Initial interpolation may still be outside. Each raw and encoded write
            # must move inward or hold, including writes between two incoming goals.
            for candidate, prior in ((raw, previous), (sent, previous_sent)):
                start = tcp_pose(prior)[0]
                tcp = validate_pose(candidate, self._diag_profile, entry_x_min=start[0])
                if tcp[2] < start[2] - 1e-10:
                    raise ValueError("workspace_entry_descends")
        else:
            validate_pose(raw, self._diag_profile)
            validate_pose(sent, self._diag_profile)
        if self._ready_pose and np.max(np.abs(np.asarray(sent) - self._measured)) > READY_LEAD_RAD + 1e-10:
            raise ValueError("ready_pose_target_lead_limit")
        if any(not self._config.limit_rad[name][0] <= min(a, b)
               or max(a, b) > self._config.limit_rad[name][1]
               for name, a, b in zip(JOINT_NAMES, raw, sent, strict=True)):
            raise ValueError("driver_joint_limit")

    def _on_diagnostic_target(self, message):
        if not self._ready_for_target():
            return
        now = time.monotonic()
        fault = self._fault(now)
        if fault:
            self._stop_diagnostic(fault)
            return
        ticket = message.header.frame_id
        issued = self._diag_tickets.get(ticket)
        if self._policy_control and issued is None:
            return  # Delayed or previous-session commands never feed the watchdog.
        if not self._consume_ticket(ticket, now):
            if self._policy_control:
                return
            self._stop_diagnostic("expired_or_unknown_target_ticket")
            return
        try:
            if tuple(message.name) != JOINT_NAMES:
                raise ValueError("diagnostic_joint_order")
            goal = np.asarray(message.position, dtype=float)
            if self._policy_control:
                _, prior = issued
                validate_pose(goal, self._diag_profile)
                # Bound a delayed goal against the newest local encoders before Week9 interpolates it.
                if np.any(np.abs(goal[:3] - self._measured[:3]) > self._arm_target_lead):
                    self._check_driver_target(goal, self._bus._sent_positions(goal))
                    goal = goal.copy()
                    goal[:3] = rate_limited_targets(self._measured[:3], goal[:3], self._arm_target_lead, uniform=True)
                    message.position = goal.tolist()
                validate_policy_goal(goal, self._measured, prior, self._diag_profile, arm_lead=self._arm_target_lead)
                validate_pose((np.asarray(self._commanded) + goal) * .5, self._diag_profile)
            else:
                prior = self._bus._sent_positions(self._commanded)
                if self._workspace_entry:
                    validate_entry_goal(goal, self._measured, prior, self._diag_profile)
                    goal = np.asarray(self._bus._sent_positions(goal))
                    validate_entry_goal(goal, self._measured, prior, self._diag_profile)
                    # Keep the other axes at exactly the preceding encoder targets.
                    message.position = goal.tolist()
                else:
                    validate_goal(goal, self._measured, prior, self._diag_profile, ready_pose=self._ready_pose)
            sent_goal = self._bus._sent_positions(goal)
            self._check_driver_target(goal, sent_goal)
        except (TypeError, ValueError) as exc:
            self._stop_diagnostic(str(exc))
            return
        if not self._policy_control or self._diag_command_at is None:
            self._diag_command_at = now
        self._diag_heartbeat = now
        self._diag_accepted_ticket = ticket
        if self._policy_control:
            self._diag_tickets = {key: record for key, record in self._diag_tickets.items() if record[0] > issued[0]}
        else:
            self._diag_tickets.clear()
        self._diag_state = "active"
        super()._on_target(message)
        if not self._policy_control:
            self._diag_accepted_ros_ns = self.get_clock().now().nanoseconds
            self._diag_ticket_to_accept_ms = (time.monotonic() - issued) * 1000.

    def _ready_for_target(self):
        return self._diag_state == "armed" or (
            self._diag_state == "active" and (
                self._policy_control or (self._diag_action_session and self._diag_command_at is None))
        )

    def _control_step(self):
        now = time.monotonic()
        now_ns = self.get_clock().now().nanoseconds
        if self._diag_state in ("armed", "active"):
            fault = self._fault(now)
            if fault:
                self._stop_diagnostic(fault)
            else:
                super()._control_step()
                if self._bus.write_failed:
                    self._stop_diagnostic("serial_write_failed")
                elif self._diag_action_session and self._diag_command_at is not None and not self._moving_to_target:
                    goal = np.array([self._targets[name] for name in JOINT_NAMES])
                    applied = self._bus._sent_positions(self._commanded)
                    write_error, tracking_error = target_errors(goal, self._measured, applied)
                    if np.max(write_error) <= ACK_TOL_RAD and (
                        self._ready_pose or np.max(tracking_error) <= TRACK_TOL_RAD
                    ):
                        self._diag_command_at = None
        ticket = applied = None
        if self._diag_state in ("armed", "active"):
            self._diag_tickets = {key: issued for key, issued in self._diag_tickets.items()
                                  if now - (issued[0] if self._policy_control else issued) < TICKET_TIMEOUT_S}
            ticket = uuid4().hex
            if self._policy_control:
                applied = list(self._bus._sent_positions(self._commanded))
            self._diag_tickets[ticket] = (now, applied) if self._policy_control else now
        self._diag_status.publish(self._diag_string(data=json.dumps(dict(
            state=self._diag_state, reason=self._diag_reason, stamp_ns=now_ns,
            session=self._diag_session, ticket=ticket, accepted_ticket=self._diag_accepted_ticket,
            accepted_ros_ns=self._diag_accepted_ros_ns, ticket_to_accept_ms=self._diag_ticket_to_accept_ms,
            action_session=self._diag_action_session, ready_for_target=self._ready_for_target(),
            policy_control=self._policy_control, workspace_entry=self._workspace_entry,
            ready_pose=self._ready_pose, applied_rad=applied,
            control_sha256=self._diag_profile.digest,
        ))))

    def stop(self):
        try:
            self._stop_diagnostic("shutdown")
            print(f"Diagnostic shutdown: {self._diag_state} ({self._diag_reason})", flush=True)
        finally:
            self._bus.close()
