"""Jetson-local watchdog for a diagnostic instance of the course ArmIoNode."""

import json
import time

import numpy as np

from .diagnostic_protocol import (
    ARM_TIMEOUT_S, COMMAND_TIMEOUT_S, FEEDBACK_TIMEOUT_S, HEARTBEAT_TIMEOUT_S, MAX_CLOCK_LEAD_NS,
    HEARTBEAT_TOPIC, STATUS_TOPIC, TARGET_TOPIC, stamp_is_fresh, validate_goal,
)
from .record_robot_feedback import JOINT_NAMES, header_stamp_ns


class DiagnosticArmMixin:
    """Reuse the course driver while guarding its diagnostic-only input."""

    def __init__(self, bus, config, *, profile):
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
        self._diag_armed_at = None
        self._diag_arm_stamp = 0
        self._diag_heartbeat = None
        self._diag_heartbeat_stamp = 0
        self._diag_command_at = None
        self._diag_command_stamp = 0
        self._diag_last_clock = None
        self._diag_state, self._diag_reason = "stop_unconfirmed", "startup"
        self._diag_string = String
        for topic in (STATUS_TOPIC, HEARTBEAT_TOPIC, TARGET_TOPIC):
            if self.resolve_topic_name(topic) != topic:
                raise ValueError(f"Diagnostic topic cannot be remapped: {topic}")
        self._diag_status = self.create_publisher(String, STATUS_TOPIC, 1)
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
            validate_goal(self._measured, self._measured, self._measured, self._diag_profile)
        except ValueError as exc:
            response.success = False
            response.message = str(exc)
            return response
        response = super()._on_set_torque(request, response)
        if not response.success:
            self._stop_diagnostic("torque_enable_failed")
            return response
        self._diag_armed_at = time.monotonic()
        self._diag_arm_stamp = self.get_clock().now().nanoseconds
        self._diag_heartbeat = self._diag_command_at = None
        self._diag_heartbeat_stamp = self._diag_command_stamp = 0
        self._diag_last_clock = self._diag_arm_stamp
        self._diag_state, self._diag_reason = "armed", ""
        return response

    def _heartbeat_fresh(self, now):
        return self._diag_heartbeat is not None and 0. <= now - self._diag_heartbeat <= HEARTBEAT_TIMEOUT_S

    def _on_diagnostic_heartbeat(self, message):
        if self._diag_state not in ("armed", "active"):
            return
        now = time.monotonic()
        now_ns = self.get_clock().now().nanoseconds
        stamp = message.stamp.sec * 1_000_000_000 + message.stamp.nanosec
        if (stamp <= self._diag_heartbeat_stamp or not stamp_is_fresh(stamp, now_ns)
                or stamp < self._diag_arm_stamp - MAX_CLOCK_LEAD_NS):
            return
        # A late message cannot renew an already expired session.
        if self._diag_heartbeat is not None and not self._heartbeat_fresh(now):
            self._stop_diagnostic("heartbeat_timeout")
            return
        self._diag_heartbeat, self._diag_heartbeat_stamp = now, stamp

    def _fault(self, now, now_ns):
        if self._diag_last_clock is not None and now_ns < self._diag_last_clock:
            return "ros_clock_rewound"
        if not self._read_fresh(now):
            return "joint_feedback_timeout"
        if self._bus.write_failed:
            return "serial_write_failed"
        if self._diag_heartbeat is not None and not self._heartbeat_fresh(now):
            return "heartbeat_timeout"
        if self._diag_command_at is not None and now - self._diag_command_at >= COMMAND_TIMEOUT_S:
            return "command_timeout"
        if now - self._diag_armed_at >= ARM_TIMEOUT_S:
            return "arming_timeout"
        return None

    def _on_diagnostic_target(self, message):
        if self._diag_state != "armed":
            return
        now = time.monotonic()
        now_ns = self.get_clock().now().nanoseconds
        fault = self._fault(now, now_ns)
        if fault:
            self._stop_diagnostic(fault)
            return
        stamp = header_stamp_ns(message)
        if (not self._heartbeat_fresh(now) or stamp < self._diag_arm_stamp - MAX_CLOCK_LEAD_NS
                or not stamp_is_fresh(stamp, now_ns)):
            self._stop_diagnostic("unleased_or_stale_target")
            return
        try:
            if tuple(message.name) != JOINT_NAMES:
                raise ValueError("diagnostic_joint_order")
            goal = np.asarray(message.position, dtype=float)
            validate_goal(goal, self._measured, self._commanded, self._diag_profile)
            if any(not self._config.limit_rad[name][0] <= value <= self._config.limit_rad[name][1]
                   for name, value in zip(JOINT_NAMES, goal, strict=True)):
                raise ValueError("driver_joint_limit")
        except (TypeError, ValueError) as exc:
            self._stop_diagnostic(str(exc))
            return
        self._diag_command_at, self._diag_command_stamp = now, stamp
        self._diag_state = "active"
        super()._on_target(message)

    def _control_step(self):
        now = time.monotonic()
        now_ns = self.get_clock().now().nanoseconds
        if self._diag_state in ("armed", "active"):
            fault = self._fault(now, now_ns)
            if fault:
                self._stop_diagnostic(fault)
            else:
                self._diag_last_clock = now_ns
                super()._control_step()
                if self._bus.write_failed:
                    self._stop_diagnostic("serial_write_failed")
        self._diag_status.publish(self._diag_string(data=json.dumps(dict(
            state=self._diag_state, reason=self._diag_reason, stamp_ns=now_ns,
            heartbeat_ready=self._diag_state == "armed" and self._heartbeat_fresh(now),
            arm_stamp_ns=self._diag_arm_stamp, accepted_stamp_ns=self._diag_command_stamp,
            control_sha256=self._diag_profile.digest,
        ))))

    def stop(self):
        try:
            self._stop_diagnostic("shutdown")
            print(f"Diagnostic shutdown: {self._diag_state} ({self._diag_reason})", flush=True)
        finally:
            self._bus.close()
