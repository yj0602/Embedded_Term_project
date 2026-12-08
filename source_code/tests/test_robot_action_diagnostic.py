import json
from dataclasses import replace
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pick_place_sac.arm_io_feedback import AppliedTargetBus
from pick_place_sac.diagnostic_arm import DiagnosticArmMixin
from pick_place_sac.diagnostic_protocol import (
    ARM_TIMEOUT_S, COMMAND_TIMEOUT_S, DEFAULT_CONTROL, HEARTBEAT_TIMEOUT_S, HEARTBEAT_TOPIC, STATUS_TOPIC,
    STEP_RAD, TARGET_TOPIC, TICKET_TIMEOUT_S, WRIST_ROLL_STEP_MAX_RAD, Profile,
)
from pick_place_sac.record_robot_feedback import APPLIED_TARGET_TOPIC, JOINT_NAMES, JOINT_TOPIC
from pick_place_sac.robot_action_diagnostic import Feedback, RosDiagnostic, plan_action, run_once


Q = np.array([0., -.7671, 1.5153, 0., 0., .2])


class FakeClock:
    def __init__(self):
        self.seconds = 100.

    def monotonic(self):
        return self.seconds

    def now(self):
        return SimpleNamespace(nanoseconds=1_800_000_000_000_000_000 + round(self.seconds * 1e9))


def stamp(ns):
    sec, nanosec = divmod(ns, 10**9)
    return SimpleNamespace(sec=sec, nanosec=nanosec)


def command(ns, joints, names=JOINT_NAMES, *, ticket=""):
    return SimpleNamespace(header=SimpleNamespace(stamp=stamp(ns), frame_id=ticket), position=joints, name=names)


class FakeBus:
    def __init__(self, clock):
        self.last_read_s = clock.monotonic()
        self.write_failed = self.fail_write = self.fail_stop = self.enabled = False
        self.disable_count = self.write_count = 0

    def write_goal(self, _goal):
        if self.fail_write:
            self.write_failed = True
        else:
            self.write_count += 1

    def disable_torque(self):
        self.disable_count += 1
        if self.fail_stop:
            raise RuntimeError("serial disconnected")
        self.enabled = False

    def verify_torque_off(self):
        if self.enabled:
            raise RuntimeError("torque register remained on")


class FakeCourseArm:
    def __init__(self, bus, config):
        self._bus = bus
        self._config = config
        self._measured, self._commanded = Q.copy(), None
        self._torque_enabled = self._moving_to_target = False
        self._targets = {}
        self.forwarded = []
        self.status = None
        self._control_timer = object()

    def get_clock(self):
        return self._config.clock

    def get_logger(self):
        return Mock()

    def create_publisher(self, _type, _topic, _depth):
        return SimpleNamespace(publish=lambda message: setattr(self, "status", json.loads(message.data)))

    @staticmethod
    def create_subscription(*args):
        return None

    @staticmethod
    def create_timer(*args, **kwargs):
        return object()

    @staticmethod
    def destroy_timer(_timer):
        return True

    @staticmethod
    def resolve_topic_name(topic):
        return topic

    def _on_set_torque(self, request, response):
        self._bus.enabled = self._torque_enabled = request.data
        self._commanded = Q.copy()
        response.success = True
        return response

    def _on_target(self, message):
        self._targets = dict(zip(message.name, message.position))
        self.forwarded.append(message.position.tolist())

    def _control_step(self):
        if self._targets:
            self._commanded = np.asarray([self._targets[name] for name in JOINT_NAMES])
            self._bus.write_goal(self._commanded)


class FakeGuardedDriver(DiagnosticArmMixin, FakeCourseArm):
    pass


class LocalTransport:
    """Exercise the actual client transaction and Jetson guard without ROS or hardware."""

    def __init__(self, guard, clock, fault=None):
        self.driver, self.clock, self.fault = guard, clock, fault
        self.commands = 0

    def spin(self):
        self.clock.seconds += .02
        if self.fault != "sensor_loss" or not self.commands:
            self.driver._bus.last_read_s = self.clock.monotonic()
        self.driver._control_step()
        if self.fault is None and self.commands and self.driver._commanded is not None:
            self.driver._measured = self.driver._commanded.copy()

    def read(self, topic):
        if self.commands and self.fault == "communication_loss":
            return None
        if self.commands and self.fault == "sensor_loss" and topic == JOINT_TOPIC:
            return None
        if topic == JOINT_TOPIC:
            value = self.driver._measured
        elif topic == APPLIED_TARGET_TOPIC:
            value = self.driver._commanded
        else:
            value = self.driver.status
        if value is None:
            return None
        return Feedback(self.clock.now().nanoseconds, self.clock.monotonic(), value)

    def only_guarded_driver(self):
        return self.fault != "wrong_driver"

    def heartbeat(self, ticket):
        self.driver._on_diagnostic_heartbeat(SimpleNamespace(
            frame_id=ticket, stamp=stamp(self.clock.now().nanoseconds + 100_000_000)))

    def send_target(self, angles, ticket):
        self.commands += 1
        self.driver._on_diagnostic_target(command(
            self.clock.now().nanoseconds + 100_000_000, np.asarray(angles), ticket=ticket))

    def request_stop(self):
        self.driver._on_set_torque(SimpleNamespace(data=False), SimpleNamespace())


def ros_types():
    class JointState:
        def __init__(self):
            self.header = SimpleNamespace()

    return {
        "rclpy.clock": SimpleNamespace(Clock=Mock(), ClockType=SimpleNamespace(STEADY_TIME=1)),
        "rclpy.qos": SimpleNamespace(QoSProfile=Mock(), ReliabilityPolicy=SimpleNamespace(BEST_EFFORT=1)),
        "std_srvs.srv": SimpleNamespace(SetBool=SimpleNamespace(Request=SimpleNamespace)),
        "sensor_msgs.msg": SimpleNamespace(JointState=JointState),
        "std_msgs.msg": SimpleNamespace(Header=type("Header", (), {}), String=SimpleNamespace),
    }


class RobotActionDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.profile = Profile.load(DEFAULT_CONTROL)
        self.clock = FakeClock()
        self.bus = FakeBus(self.clock)
        config = SimpleNamespace(joint_names=JOINT_NAMES, clock=self.clock, control_hz=30.,
                                 limit_rad=dict(zip(JOINT_NAMES, zip(self.profile.low, self.profile.high))))
        self.enterContext(patch.dict(sys.modules, ros_types()))
        self.enterContext(patch("pick_place_sac.diagnostic_arm.time", self.clock))
        self.driver = FakeGuardedDriver(self.bus, config, profile=self.profile)

    def arm(self):
        response = self.driver._on_set_torque(SimpleNamespace(data=True), SimpleNamespace())
        self.assertTrue(response.success)

    def test_presets_keep_inactive_joints_and_xyz_keeps_requested_direction(self):
        cases = (("xyz", [0., 0., .2], [0, 1, 2]), ("roll", .1, [4]), ("flex", -.1, [3]),
                 ("gripper", "open", [5]), ("gripper", "close", [5]))
        for kind, values, active in cases:
            with self.subTest(kind=kind, values=values):
                row = plan_action(kind, values, Q, Q, self.profile)
                change = np.asarray(row["joint_delta_rad"])
                disabled = sorted(set(range(6)) - set(active))
                np.testing.assert_array_equal(change[disabled], 0.)
                self.assertGreater(np.max(np.abs(change)), 0.)
                self.assertLessEqual(np.max(np.abs(change)), STEP_RAD + 1e-10)
                if kind == "xyz":
                    self.assertGreater(row["candidate_tcp_xyz_m"][2], row["start_tcp_xyz_m"][2])
                if kind == "gripper":
                    self.assertEqual(change[5] > 0., values == "open")
        raw = plan_action("action", [0.] * 6, Q, Q, self.profile)
        self.assertEqual(raw["policy_action"], [0.] * 6)
        self.assertGreater(raw["joint_delta_rad"][5], 0.)
        for values in ([0.] * 5, [float("nan")] * 6, [1.01] * 6):
            with self.assertRaisesRegex(ValueError, "finite action"):
                plan_action("action", values, Q, Q, self.profile)

    def test_read_only_ros_and_dry_run_create_no_publisher_or_command(self):
        node = Mock()
        RosDiagnostic(node, Mock(), execute=False)
        node.create_publisher.assert_not_called()
        transport = LocalTransport(self.driver, self.clock)
        result = run_once(transport, "roll", .1, self.profile, clock=self.clock.monotonic)
        self.assertEqual(result["status"], "dry_run")
        self.assertFalse(result["hardware_output"])
        self.assertEqual(transport.commands, 0)

    def test_approved_path_forwards_one_command_then_verifies_torque_off(self):
        self.arm()
        transport = LocalTransport(self.driver, self.clock)
        result = run_once(transport, "roll", .1, self.profile, execute=True, clock=self.clock.monotonic)
        self.assertEqual(result["status"], "settled")
        self.assertTrue(result["torque_off_confirmed"])
        self.assertEqual(result["stop_reason"], "heartbeat_timeout")
        self.assertEqual(transport.commands, 1)
        self.assertEqual(len(self.driver.forwarded), 1)
        self.assertFalse(self.bus.enabled)
        node = Mock()
        node.resolve_topic_name.side_effect = lambda name: name
        ns = self.clock.now().nanoseconds
        node.get_clock.return_value.now.return_value = SimpleNamespace(nanoseconds=ns, to_msg=lambda: stamp(ns))
        ros = RosDiagnostic(node, Mock(), execute=True)
        goal = result["joint_target_rad"]
        ros.send_target(goal, "target-ticket")
        self.assertEqual([call.args[1] for call in node.create_publisher.call_args_list], [TARGET_TOPIC, HEARTBEAT_TOPIC])
        message = ros.target_pub.publish.call_args.args[0]
        self.assertEqual(message.header.frame_id, "target-ticket")
        self.assertEqual((message.name, message.position), (list(JOINT_NAMES), goal))

    def test_ik_rejection_sends_no_goal_and_releases_armed_driver(self):
        self.arm()
        transport = LocalTransport(self.driver, self.clock)
        with patch("pick_place_sac.robot_action_diagnostic.preview_target", return_value=SimpleNamespace(
                targets_rad=None, reason="ik_rejected")):
            result = run_once(transport, "xyz", [.2, 0., 0.], self.profile,
                              execute=True, clock=self.clock.monotonic)
        self.assertFalse(result["hardware_output"])
        self.assertEqual(result["reason"], "ik_rejected")
        self.assertTrue(result["torque_off_confirmed"])
        self.assertEqual(transport.commands, 0)
        self.assertEqual(self.bus.write_count, 0)

    def test_network_loss_stops_locally_without_pc_confirmation(self):
        self.arm()
        transport = LocalTransport(self.driver, self.clock, fault="communication_loss")
        result = run_once(transport, "roll", .1, self.profile, execute=True, clock=self.clock.monotonic)
        self.assertEqual(result["status"], "stop_unconfirmed")
        self.assertEqual(self.driver.status["reason"], "heartbeat_timeout")
        self.assertFalse(self.bus.enabled)
        self.assertEqual(transport.commands, 1)

    def test_sensor_loss_stops_and_confirms_release(self):
        self.arm()
        transport = LocalTransport(self.driver, self.clock, fault="sensor_loss")
        result = run_once(transport, "roll", .1, self.profile, execute=True, clock=self.clock.monotonic)
        self.assertEqual(result["reason"], "feedback_or_communication_lost")
        self.assertEqual(result["stop_reason"], "joint_feedback_timeout")
        self.assertTrue(result["torque_off_confirmed"])
        self.assertEqual(transport.commands, 1)

    def test_command_timeout_stops_even_if_heartbeats_continue(self):
        self.arm()
        transport = LocalTransport(self.driver, self.clock, fault="does_not_settle")
        result = run_once(transport, "roll_rad", .016, self.profile, execute=True, clock=self.clock.monotonic)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("timeout", result["reason"])
        self.assertEqual(result["stop_reason"], "command_timeout")
        self.assertTrue(result["torque_off_confirmed"])
        self.assertAlmostEqual(result["max_write_error_rad"], 0.)
        self.assertAlmostEqual(result["max_tracking_error_rad"], .016)
        self.assertEqual(result["wrist_roll_peak_movement_rad"], 0.)
        self.assertLessEqual(self.clock.monotonic() - self.driver._diag_command_at, COMMAND_TIMEOUT_S + .05)

    def test_expanded_wrist_roll_step_reaches_jetson_and_keeps_other_axes_fixed(self):
        for displacement in (.016, -WRIST_ROLL_STEP_MAX_RAD):
            with self.subTest(displacement=displacement):
                self.driver._measured = Q.copy()
                self.arm()
                transport = LocalTransport(self.driver, self.clock)
                result = run_once(transport, "roll_rad", displacement, self.profile,
                                  execute=True, clock=self.clock.monotonic)
                self.assertEqual(result["status"], "settled")
                self.assertTrue(result["torque_off_confirmed"])
                np.testing.assert_allclose(self.driver.forwarded[-1] - Q, [0, 0, 0, 0, displacement, 0])

    def test_wrist_roll_expansion_rejects_out_of_range_and_mixed_goals(self):
        with self.assertRaisesRegex(ValueError, "Wrist Roll displacement"):
            plan_action("roll_rad", .033, Q, Q, self.profile)
        workspace = self.profile.workspace.copy()
        workspace[1] = [-.00005, .00005]
        with self.assertRaisesRegex(ValueError, "diagnostic_tcp_workspace"):
            plan_action("roll_rad", .016, Q, Q, replace(self.profile, workspace=workspace))
        high = self.profile.high.copy()
        high[4] = .012
        limited = plan_action("roll_rad", .016, Q, Q, replace(self.profile, high=high))
        self.assertAlmostEqual(limited["joint_target_rad"][4], .012)
        for roll, other in ((.033, 0.), (.016, .001)):
            with self.subTest(roll=roll, other=other):
                self.arm()
                transport = LocalTransport(self.driver, self.clock)
                transport.spin()
                goal = Q + [0., 0., 0., other, roll, 0.]
                transport.send_target(goal, self.driver.status["ticket"])
                self.assertEqual(self.driver._diag_reason, "diagnostic_step_limit")
                self.assertFalse(self.driver.forwarded)
                self.assertFalse(self.bus.enabled)

    def test_serial_failure_latches_stop_unconfirmed_and_prevents_rearming(self):
        self.arm()
        self.bus.fail_write = self.bus.fail_stop = True
        transport = LocalTransport(self.driver, self.clock)
        result = run_once(transport, "roll", .1, self.profile, execute=True, clock=self.clock.monotonic)
        self.assertEqual(result["status"], "stop_unconfirmed")
        self.assertIn("serial_write_failed", result["stop_reason"])
        self.assertFalse(self.driver._torque_enabled)
        self.assertEqual(self.driver._targets, {})
        response = self.driver._on_set_torque(SimpleNamespace(data=True), SimpleNamespace())
        self.assertFalse(response.success)

    def test_legacy_and_repeated_target_are_ignored_and_stale_target_trips(self):
        self.arm()
        transport = LocalTransport(self.driver, self.clock)
        goal = Q.copy()
        goal[4] += STEP_RAD
        self.driver._on_target(command(self.clock.now().nanoseconds, goal))
        self.assertFalse(self.driver.forwarded)
        transport.spin()
        expired = self.driver.status["ticket"]
        self.clock.seconds += TICKET_TIMEOUT_S + .01
        transport.spin()
        transport.send_target(goal, expired)
        self.assertEqual(self.driver._diag_reason, "expired_or_unknown_target_ticket")
        self.assertFalse(self.driver.forwarded)
        self.arm()
        transport.spin()
        previous_session = self.driver.status["ticket"]
        transport.request_stop()
        self.arm()
        transport.spin()
        transport.send_target(goal, previous_session)
        self.assertEqual(self.driver._diag_reason, "expired_or_unknown_target_ticket")
        self.assertFalse(self.driver.forwarded)
        self.arm()
        transport.spin()
        ticket = self.driver.status["ticket"]
        transport.send_target(goal, ticket)
        transport.send_target(goal, ticket)
        self.assertEqual(len(self.driver.forwarded), 1)

    def test_pc_feedback_uses_local_reception_with_clock_skew(self):
        node = Mock()
        io = RosDiagnostic(node, Mock(), execute=False)
        ns = self.clock.now().nanoseconds
        node.get_clock.return_value.now.return_value.nanoseconds = ns
        with patch("pick_place_sac.robot_action_diagnostic.time", self.clock):
            for offset in (-100_000_000, 100_000_000):
                io.latest.clear()
                io.cache_sample(JOINT_TOPIC, ns + offset, Q)
                io.cache_sample(JOINT_TOPIC, ns + offset - 1, Q + 1)
                np.testing.assert_array_equal(io.read(JOINT_TOPIC).value, Q)
                self.clock.seconds += .21
                self.assertIsNone(io.read(JOINT_TOPIC))

    def test_no_valid_arm_or_heartbeat_cannot_leave_torque_enabled(self):
        self.arm()
        self.clock.seconds += ARM_TIMEOUT_S + .01
        self.bus.last_read_s = self.clock.monotonic()
        self.driver._control_step()
        self.assertEqual(self.driver.status["reason"], "arming_timeout")
        self.arm()
        transport = LocalTransport(self.driver, self.clock)
        transport.spin()
        goal = Q.copy()
        goal[4] += STEP_RAD
        transport.send_target(goal, self.driver.status["ticket"])
        transport.spin()
        ticket = self.driver.status["ticket"]
        transport.heartbeat(ticket)
        last_heartbeat = self.driver._diag_heartbeat
        transport.spin()
        transport.heartbeat(ticket)
        self.assertEqual(self.driver._diag_heartbeat, last_heartbeat)
        self.clock.seconds += HEARTBEAT_TIMEOUT_S + .01
        self.bus.last_read_s = self.clock.monotonic()
        self.driver._control_step()
        self.assertEqual(self.driver.status["reason"], "heartbeat_timeout")
        self.assertFalse(self.bus.enabled)

    def test_guard_blocks_oversized_goal_and_client_rejects_wrong_driver(self):
        self.arm()
        transport = LocalTransport(self.driver, self.clock, fault="wrong_driver")
        result = run_once(transport, "gripper", "open", self.profile, execute=True, clock=self.clock.monotonic)
        self.assertEqual(result["reason"], "startup_timeout_waiting_for_feedback_or_armed_driver")
        self.assertEqual(transport.commands, 0)
        goal = Q.copy()
        goal[5] += .01
        transport.send_target(goal, self.driver.status["ticket"])
        self.assertEqual(self.driver._diag_reason, "diagnostic_step_limit")
        self.assertFalse(self.driver.forwarded)
        self.assertFalse(self.bus.enabled)


class TorqueReadbackTest(unittest.TestCase):
    def test_all_servos_must_report_torque_off(self):
        packet = Mock()
        packet.read1ByteTxRx.return_value = (0, 0, 0)
        bus = AppliedTargetBus(SimpleNamespace(_controller=SimpleNamespace(packet_handler=packet),
                               config=SimpleNamespace(servo_id=dict(zip(JOINT_NAMES, range(1, 7))))), JOINT_NAMES)
        bus.verify_torque_off()
        self.assertEqual([call.args for call in packet.read1ByteTxRx.call_args_list], [(i, 40) for i in range(1, 7)])
        packet.read1ByteTxRx.side_effect = [(0, 0, 0)] * 5 + [(1, 0, 0)]
        with self.assertRaisesRegex(RuntimeError, "gripper"):
            bus.verify_torque_off()


if __name__ == "__main__":
    unittest.main()
