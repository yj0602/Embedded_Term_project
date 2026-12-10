import csv
import json
from dataclasses import replace
from io import StringIO
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pick_place_sac.arm_io_feedback import AppliedTargetBus
from pick_place_sac.diagnostic_arm import DiagnosticArmMixin
from pick_place_sac.diagnostic_protocol import (
    ARM_TIMEOUT_S, COMMAND_TIMEOUT_S, DEFAULT_CONTROL, HEARTBEAT_TIMEOUT_S, HEARTBEAT_TOPIC, READY_LEAD_RAD, STATUS_TOPIC,
    SPEED_RAD_S, STEP_RAD, TARGET_TOPIC, TICKET_TIMEOUT_S, TRACK_TOL_RAD, WRIST_ROLL_STEP_MAX_RAD,
    Profile, target_errors, validate_goal,
)
from pick_place_sac.record_robot_feedback import APPLIED_TARGET_TOPIC, JOINT_NAMES, JOINT_TOPIC
from pick_place_sac.robot_action_diagnostic import (
    ENCODER_TICK_RAD, READY_RAD, Feedback, RosDiagnostic, plan_action, ready_path_checker, ready_source,
    run_once, run_sequence, write_measurement_csv,
)
from pick_place_sac.ros_policy_candidate import run_stream
from pick_place_sac.real_robot_ik import ARM_TARGET_LEAD_RAD, tcp_pose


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

    @staticmethod
    def _sent_positions(positions):
        return np.asarray(positions).copy()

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

    def test_joint_tick_csv_distinguishes_motion_from_a_small_untracked_goal(self):
        for index, name in enumerate(JOINT_NAMES):
            plan = plan_action("joint_ticks", (name, 1), Q, Q, self.profile)
            delta = np.asarray(plan["joint_target_rad"]) - Q
            np.testing.assert_allclose(delta, np.eye(6)[index] * ENCODER_TICK_RAD)
        values = "elbow_flex", 1
        plan = plan_action("joint_ticks", values, Q, Q, self.profile)
        plan.update(status="settled", publish_monotonic_s=100., accepted_ros_ns=1_000_000_000,
                    publish_to_accept_upper_ms=20.)
        goal = plan["joint_target_rad"]
        for moved in (False, True):
            joint = [Feedback(990_000_000, 99.99, Q)]
            joint += [Feedback(1_000_000_000 + i * 50_000_000, 100. + i * .05, goal if moved else Q)
                      for i in (1, 2, 3)]
            write = [Feedback(1_020_000_000, 100.02, goal)]
            output = StringIO()
            write_measurement_csv(output, values, plan, {JOINT_TOPIC: joint, APPLIED_TARGET_TOPIC: write})
            summary = list(csv.DictReader(StringIO(output.getvalue())))[-1]
            self.assertEqual(summary["responded"], str(moved))
            self.assertEqual(summary["settled_ms"], "150.0" if moved else "")
            self.assertEqual(summary["publish_to_motion_sample_upper_ms"], "70.0" if moved else "")

    def test_policy_execution_uses_status_and_one_measured_joint_stream(self):
        node = Mock()
        node.resolve_topic_name.side_effect = lambda topic: topic
        io = RosDiagnostic(node, Mock(), execute=True, policy_control=True)
        self.assertEqual([call.args[1] for call in node.create_subscription.call_args_list],
                         [JOINT_TOPIC, STATUS_TOPIC])
        self.assertEqual([call.args[1] for call in node.create_publisher.call_args_list], [TARGET_TOPIC])
        io.cache_sample(JOINT_TOPIC, 1, Q)
        io.cache_sample(JOINT_TOPIC, 50_000_001, Q + .01)
        latest = io.read(JOINT_TOPIC)
        self.assertEqual(latest.velocity_source, "position_difference")
        np.testing.assert_allclose(latest.velocity, [.2] * 6)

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

    def test_sequence_uses_fresh_state_and_keeps_torque_until_finished(self):
        self.driver._diag_action_session = True
        self.arm()
        transport = LocalTransport(self.driver, self.clock)
        inputs = iter([("roll", .1), ("roll", .1), ("xyz", [0., 0., 0.]), ("gripper", "open")])
        rows = []

        def next_action(joint, applied):
            self.assertTrue(self.bus.enabled)
            np.testing.assert_allclose(joint, applied)
            return next(inputs, None)

        result = run_sequence(transport, next_action, self.profile, emit=rows.append, clock=self.clock.monotonic)
        self.assertEqual(result["status"], "settled")
        self.assertTrue(result["torque_off_confirmed"])
        self.assertEqual(result["steps_completed"], 4)
        self.assertEqual(self.bus.disable_count, 1)
        self.assertAlmostEqual(rows[1]["joint_target_rad"][4] - rows[0]["joint_target_rad"][4], STEP_RAD)
        np.testing.assert_allclose(rows[2]["joint_target_rad"], rows[1]["joint_target_rad"])
        self.assertGreater(rows[3]["joint_target_rad"][5], Q[5])

    def test_ready_pose_uses_guard_and_stops_on_lost_feedback_or_tracking(self):
        for fault in (None, "sensor_loss", "frozen"):
            with self.subTest(fault=fault):
                self.setUp()
                self.driver._measured = READY_RAD + [0., .027, -.035, 0., 0., 0.]
                self.driver._diag_action_session = True
                self.driver._ready_pose = True
                self.arm()
                self.driver._commanded = self.driver._measured.copy()
                transport = LocalTransport(self.driver, self.clock, fault=fault)
                result = run_sequence(transport, ready_source(ready_path_checker(self.profile), self.clock.monotonic),
                                      self.profile, ready_pose=True, emit=lambda _: None, clock=self.clock.monotonic)
                self.assertTrue(result["torque_off_confirmed"])
                if fault is None:
                    self.assertEqual(result["status"], "settled", result)
                    np.testing.assert_allclose(self.driver._measured, READY_RAD, atol=TRACK_TOL_RAD)
                    self.assertGreater(transport.commands, 1)
                else:
                    self.assertEqual(result["status"], "blocked")
                    if fault == "sensor_loss":
                        self.assertEqual(transport.commands, 1, result)
                    else:
                        self.assertEqual(result["reason"], "ready_pose_tracking_stalled", result)

    def test_sequence_stops_after_a_failed_action_without_sending_the_rest(self):
        self.driver._diag_action_session = True
        self.arm()
        transport = LocalTransport(self.driver, self.clock)
        inputs = iter([("roll", .1), ("xyz", [0.1, 0., 0.]), ("gripper", "open")])
        with patch("pick_place_sac.robot_action_diagnostic.preview_target",
                   return_value=SimpleNamespace(targets_rad=None, reason="ik_rejected")):
            result = run_sequence(transport, lambda *_: next(inputs, None), self.profile,
                                  emit=lambda _: None, clock=self.clock.monotonic)
        self.assertEqual(result["reason"], "ik_rejected")
        self.assertEqual(result["steps_completed"], 1)
        self.assertEqual(transport.commands, 1)
        self.assertTrue(result["torque_off_confirmed"])

    def test_gripper_outside_policy_bounds_can_step_inward_but_not_outward(self):
        for start, mode, direction in ((.8, "close", -1), (0., "open", 1)):
            q = Q.copy()
            q[-1] = start
            plan = plan_action("gripper", mode, q, q, self.profile)
            self.assertAlmostEqual(plan["joint_delta_rad"][-1], direction * STEP_RAD)
            wrong = q.copy()
            wrong[-1] -= direction * STEP_RAD
            with self.assertRaisesRegex(ValueError, "diagnostic_gripper_limit"):
                validate_goal(wrong, q, q, self.profile)

    def week09_fixture(self):
        directory = Path(__file__).resolve().parents[2] / "reference_labs/week09/source_code"
        if not (directory / "arm_io.py").is_file():
            self.skipTest("Optional Week9 reference checkout is unavailable")
        hardware = runpy.run_path(str(directory / "hardware_interface.py"))
        config = hardware["load_joint_config"](str(directory / "joints.yaml"))
        servo = hardware["FeetechBus"].__new__(hardware["FeetechBus"])
        servo.config = config
        services = SimpleNamespace(SetBool=SimpleNamespace(Request=SimpleNamespace, Response=SimpleNamespace))
        with patch.dict(sys.modules, {
            "week09_fixture.hardware_interface": SimpleNamespace(
                FeetechBus=type(servo), JointConfig=type(config), load_joint_config=hardware["load_joint_config"]),
            "ament_index_python.packages": SimpleNamespace(get_package_share_directory=Mock()),
            "rclpy": Mock(), "rclpy.node": SimpleNamespace(Node=object),
            "rclpy.executors": SimpleNamespace(ExternalShutdownException=RuntimeError),
            "std_srvs.srv": services,
        }):
            course = runpy.run_path(str(directory / "arm_io.py"), run_name="week09_fixture.arm_io")
        driver_step = course["ArmIoNode"]._control_step
        driver_step.__globals__["time"] = self.clock
        return config, AppliedTargetBus(servo, JOINT_NAMES)._sent_positions, course["ArmIoNode"]

    def test_workspace_entry_uses_week09_ramp_and_stops_on_entry(self):
        config, quantize, course = self.week09_fixture()
        config = replace(config, max_vel_rad_s=dict.fromkeys(JOINT_NAMES, SPEED_RAD_S))
        config.clock = self.clock
        self.bus._sent_positions = quantize
        driver = FakeGuardedDriver(self.bus, config, profile=self.profile,
                                   action_session=True, workspace_entry=True)
        start = np.asarray(quantize([.32560657, -1.29477148, 1.12293191, 1.26440487, .04570705, .2]))
        driver._measured = start.copy()
        driver._last_write_time = self.clock.monotonic()
        response = driver._on_set_torque(SimpleNamespace(data=True), SimpleNamespace())
        self.assertTrue(response.success)
        driver._commanded = start.copy()
        driver._targets = dict(zip(JOINT_NAMES, start))
        writes = []

        def write(positions, _speed, _accel):
            sent = quantize(positions)
            self.bus.check_target(positions, sent)
            writes.append(sent)

        self.bus.write_positions = write
        transport = LocalTransport(driver, self.clock, fault="entry")
        base_spin, base_read = transport.spin, transport.read

        def spin():
            self.clock.seconds += 1. / config.control_hz - .02
            base_spin()
            if writes and self.bus.enabled:
                driver._measured = np.asarray(writes[-1])

        transport.spin = spin
        transport.read = lambda topic: (
            Feedback(self.clock.now().nanoseconds, self.clock.monotonic(), quantize(driver._commanded))
            if topic == APPLIED_TARGET_TOPIC and driver._commanded is not None else base_read(topic))
        with patch.object(FakeCourseArm, "_control_step", course._control_step), patch.object(
                FakeCourseArm, "_on_target", course._on_target):
            result = run_sequence(transport, lambda q, _: (
                ("workspace_entry", True) if tcp_pose(q)[0][0] < self.profile.workspace[0, 0] else None),
                self.profile, workspace_entry=True, emit=lambda _: None, clock=self.clock.monotonic)
        self.assertEqual(result["status"], "settled", result)
        self.assertTrue(result["torque_off_confirmed"])
        self.assertGreaterEqual(tcp_pose(writes[-1])[0][0], self.profile.workspace[0, 0])
        xyz = np.array([tcp_pose(q)[0] for q in [start, *writes]])
        self.assertTrue(np.all(np.diff(xyz[:, 0]) >= -1e-10))
        self.assertTrue(np.all(np.diff(xyz[:, 2]) >= -1e-10))
        self.assertTrue(np.all(np.asarray(writes)[:, 3:] == start[3:]))
        with self.assertRaisesRegex(ValueError, "diagnostic_tcp_workspace"):
            validate_goal(start, start, start, self.profile)

    def test_ready_pose_accumulates_beyond_servo_deadband_with_week09(self):
        config, quantize, course = self.week09_fixture()
        config = replace(config, max_vel_rad_s=dict.fromkeys(JOINT_NAMES, SPEED_RAD_S))
        config.clock = self.clock
        self.bus._sent_positions = quantize
        driver = FakeGuardedDriver(self.bus, config, profile=self.profile, action_session=True, ready_pose=True)
        start = quantize(READY_RAD) + ENCODER_TICK_RAD * np.array([0, 14, -14, 0, 0, 0])
        driver._measured = start.copy()
        driver._last_write_time = self.clock.monotonic()
        self.assertTrue(driver._on_set_torque(SimpleNamespace(data=True), SimpleNamespace()).success)
        driver._commanded = start.copy()
        driver._targets = dict(zip(JOINT_NAMES, start))
        writes, rows, heartbeats = [], [], []
        transport = LocalTransport(driver, self.clock, fault="deadband")
        base_spin, base_read, base_heartbeat = transport.spin, transport.read, transport.heartbeat

        def write(positions, _speed, _accel):
            sent = quantize(positions)
            self.bus.check_target(positions, sent)
            writes.append(np.asarray(positions).copy())
            moving = np.abs(sent - driver._measured) > 5.5 * ENCODER_TICK_RAD
            driver._measured = np.where(moving, sent, driver._measured)

        def spin():
            self.clock.seconds += 1. / config.control_hz - .02
            base_spin()

        def heartbeat(ticket):
            heartbeats.append(self.clock.monotonic())
            base_heartbeat(ticket)

        self.bus.write_positions = write
        transport.spin, transport.heartbeat = spin, heartbeat
        transport.read = lambda topic: (
            Feedback(self.clock.now().nanoseconds, self.clock.monotonic(), quantize(driver._commanded))
            if topic == APPLIED_TARGET_TOPIC and driver._commanded is not None else base_read(topic))
        with patch.object(FakeCourseArm, "_control_step", course._control_step), patch.object(
                FakeCourseArm, "_on_target", course._on_target):
            result = run_sequence(transport, ready_source(ready_path_checker(self.profile), self.clock.monotonic),
                                  self.profile, ready_pose=True, emit=rows.append, clock=self.clock.monotonic)
        self.assertEqual(result["status"], "settled", result)
        self.assertTrue(result["torque_off_confirmed"])
        np.testing.assert_allclose(rows[0]["measured_rad"], start)
        self.assertGreater(abs(rows[-1]["measured_rad"][2] - start[2]), 5 * ENCODER_TICK_RAD)
        self.assertGreater(len(heartbeats), 0)
        self.assertLessEqual(np.max(np.abs(np.diff([start, *writes], axis=0))),
                             SPEED_RAD_S / config.control_hz + 1e-10)
        self.assertLessEqual(np.max(np.abs([row["tracking_error_rad"] for row in rows])),
                             READY_LEAD_RAD + 1e-10)

    def test_actual_week09_ramp_with_encoder_quantization_and_lag(self):
        config, self.bus._sent_positions, course = self.week09_fixture()
        self.driver._diag_action_session = True
        self.driver._config = replace(config, max_vel_rad_s=dict.fromkeys(JOINT_NAMES, SPEED_RAD_S))
        self.driver._config.clock = self.clock
        self.driver._last_write_time = 0.
        self.arm()
        self.driver._measured = np.asarray(self.bus._sent_positions(Q))
        self.driver._commanded = self.driver._measured.copy()
        writes = []
        self.bus.write_positions = lambda positions, speed, acceleration: writes.append(
            (np.asarray(positions), speed, acceleration))
        transport = LocalTransport(self.driver, self.clock, fault="quantized_lag")
        actual_spin = transport.spin
        start = self.driver._measured.copy()
        last_update = self.clock.monotonic()
        lag_ticks = 2

        def spin():
            nonlocal last_update
            self.clock.seconds += 1. / config.control_hz - .02
            actual_spin()
            if self.clock.monotonic() - last_update >= 1. / config.publish_hz and writes and self.bus.enabled:
                sent = self.bus._sent_positions(writes[-1][0])
                self.driver._measured = np.asarray(sent)
                if abs(sent[4] - start[4]) > .0031:
                    self.driver._measured[4] -= lag_ticks * (2 * np.pi / config.ticks_per_rev)
                last_update = self.clock.monotonic()

        transport.spin = spin
        send = transport.send_target

        def send_after_delay(goal, ticket):
            spin()
            spin()
            send(goal, ticket)

        transport.send_target = send_after_delay
        read = transport.read
        transport.read = lambda topic: (
            Feedback(self.clock.now().nanoseconds, self.clock.monotonic(), self.bus._sent_positions(writes[-1][0]))
            if topic == APPLIED_TARGET_TOPIC and writes and self.bus.enabled else read(topic)
        )
        rows = []
        with patch.object(FakeCourseArm, "_control_step", course._control_step), patch.object(
            FakeCourseArm, "_on_target", course._on_target
        ):
            actions = iter([("roll", .001), ("roll", .1), ("xyz", [0, 0, .1]),
                            ("flex", -.1), ("gripper", "open")])
            result = run_sequence(transport, lambda *_: next(actions, None), self.profile,
                                  emit=rows.append, clock=self.clock.monotonic)
        self.assertEqual(result["status"], "settled")
        self.assertTrue(result["torque_off_confirmed"])
        self.assertEqual(len(rows), 5)
        self.assertFalse(rows[0]["encoder_target_changed"])
        self.assertEqual({(speed, accel) for _, speed, accel in writes}, {(3000, 30)})
        self.assertLessEqual(np.max(np.abs(np.diff([start, *(q for q, _, _ in writes)], axis=0))),
                             SPEED_RAD_S / config.control_hz + 1e-10)
        tick = 2 * np.pi / config.ticks_per_rev
        raw, measured, sent = (start + [0, 0, 0, 0, ticks * tick, 0] for ticks in (5.52, 3, 6))
        self.assertLess(abs(raw[4] - measured[4]), TRACK_TOL_RAD)
        self.assertGreater(target_errors(raw, measured, sent)[1][4], TRACK_TOL_RAD)

    def test_policy_stream_with_week09_ramp_quantization_and_watchdog(self):
        for fault in (None, "slow_xyz", "frozen_xyz", "frozen", "communication_loss", "sensor_loss", "expired_ticket"):
            with self.subTest(fault=fault):
                self.clock.seconds = 100.
                config, quantize, course = self.week09_fixture()
                config.clock = self.clock
                bus = FakeBus(self.clock)
                bus._sent_positions = quantize
                driver = FakeGuardedDriver(bus, config, profile=self.profile, policy_control=True)
                driver._last_write_time = self.clock.monotonic()
                driver._on_set_torque(SimpleNamespace(data=True), SimpleNamespace())
                xyz_trial = fault in ("slow_xyz", "frozen_xyz")
                start = np.asarray(quantize([0., -.97467, 1.65880, 0., 0., .2] if xyz_trial else Q))
                driver._measured = start.copy()
                driver._commanded = start.copy()
                writes, received, measurements, status, rows, sent_at = [], [], [], [], [], []
                servo = start.copy()
                next_read = next_control = self.clock.monotonic()
                latency = .075 if fault != "expired_ticket" else TICKET_TIMEOUT_S + .01

                def write(positions, speed, acceleration):
                    bus.check_target(positions, quantize(positions))
                    writes.append((np.array(positions), speed, acceleration))

                bus.write_positions = write

                def spin(timeout=.02):
                    nonlocal next_read, next_control, servo
                    deadline = self.clock.monotonic() + timeout
                    while min(next_read, next_control, received[0][0] if received else np.inf) <= deadline:
                        event = min(next_read, next_control, received[0][0] if received else np.inf)
                        self.clock.seconds = event
                        if next_read == event:
                            next_read += 1. / config.publish_hz
                            if fault != "sensor_loss" or not writes:
                                bus.last_read_s = event
                                if writes and bus.enabled and fault not in ("frozen", "frozen_xyz"):
                                    target = np.asarray(quantize(writes[-1][0]))
                                    tick = 2 * np.pi / config.ticks_per_rev
                                    if fault == "slow_xyz":
                                        servo += np.clip(target - servo, -tick, tick)
                                    else:
                                        # Follow the target with a two-tick residual.
                                        servo = target - np.clip(target - servo, -2 * tick, 2 * tick)
                                driver._measured = np.asarray(quantize(servo))
                                measurements.append(Feedback(self.clock.now().nanoseconds, event, driver._measured))
                        if next_control == event:
                            next_control += 1. / config.control_hz
                            driver._control_step()
                            status.append(Feedback(driver.status["stamp_ns"], event, driver.status))
                        if received and received[0][0] == event:
                            _, message = received.pop(0)
                            driver._on_diagnostic_target(message)
                    self.clock.seconds = deadline

                def read(topic):
                    if fault == "communication_loss" and writes:
                        return None
                    messages = {JOINT_TOPIC: measurements, STATUS_TOPIC: status, APPLIED_TARGET_TOPIC: measurements}[topic]
                    if messages and self.clock.monotonic() - messages[-1].arrival <= .2:
                        return messages[-1]

                def send(goal, ticket):
                    sent_at.append(self.clock.monotonic())
                    received.append((self.clock.monotonic() + latency, command(
                        self.clock.now().nanoseconds + 100_000_000, goal, ticket=ticket)))

                def stop():
                    if fault != "communication_loss":
                        driver._on_set_torque(SimpleNamespace(data=False), SimpleNamespace())

                transport = SimpleNamespace(spin=spin, read=read, send_target=send, only_guarded_driver=lambda: True,
                                            request_stop=stop)
                hold = float(np.interp(start[-1], self.profile.control["gripper_target_rad"], [-1., 1.]))
                direct = [
                    [0, 0, .1, 0, 0, hold], [0, 0, 0, .3, 0, hold],
                    [0, 0, 0, 0, -.2, hold], [0, 0, 0, 0, 0, 1.], [0, 0, 0, 0, 0, -1.],
                ]
                repeated = [.1, 0, 0, 0, 0, hold] if xyz_trial else [0, 0, 0, 1., 0, hold]
                actions = iter(direct if fault is None else [repeated] * 40)
                with patch.object(FakeCourseArm, "_control_step", course._control_step), patch.object(
                    FakeCourseArm, "_on_target", course._on_target
                ):
                    result = run_stream(transport, self.profile, lambda *_: next(actions), execute=True,
                                        emit=rows.append, clock=self.clock.monotonic, duration=2.)
                if fault is None:
                    self.assertEqual(result["reason"], "completed")
                    self.assertEqual(result["commands_sent"], len(direct))
                    self.assertTrue(result["torque_off_confirmed"])
                    np.testing.assert_allclose(np.diff(sent_at), .04)
                    self.assertLess(len({tuple(row["measured_rad"]) for row in rows[:-1]}), len(direct))
                    self.assertTrue(any(max(row["tracking_error_rad"]) > TRACK_TOL_RAD for row in rows[:-1]))
                    self.assertEqual({(speed, accel) for _, speed, accel in writes}, {(3000, 30)})
                    max_steps = np.array([config.max_vel_rad_s[name] for name in JOINT_NAMES]) / config.control_hz
                    self.assertTrue(np.all(np.abs(np.diff([start, *(q for q, _, _ in writes)], axis=0))
                                           <= max_steps + 1e-10))
                    self.assertFalse(bus.enabled)
                elif fault == "slow_xyz":
                    self.assertEqual(result["reason"], "completed", result)
                    self.assertEqual(result["commands_sent"], 40)
                    self.assertGreater(rows[-2]["tcp_xyz_m"][0], rows[0]["tcp_xyz_m"][0])
                    self.assertTrue(result["torque_off_confirmed"])
                    for row in rows[:-1]:
                        error = np.abs(np.asarray(row["goal_rad"][:3]) - row["measured_rad"][:3])
                        self.assertTrue(np.all(error <= ARM_TARGET_LEAD_RAD + 1e-10), row)
                    first = rows[0]
                    self.assertAlmostEqual(first["requested_tcp_xyz_m"][0] - first["tcp_xyz_m"][0], .00128)
                    self.assertGreater(first["goal_tcp_xyz_m"][0] - first["tcp_xyz_m"][0], .0006)
                    arm_writes = np.asarray([start, *(q for q, _, _ in writes)])[:, :3]
                    self.assertTrue(np.all(np.abs(np.diff(arm_writes, axis=0)) <= .35 / config.control_hz + 1e-10))
                elif fault == "frozen_xyz":
                    self.assertEqual(result["reason"], "policy_tracking_error_persistent", result)
                    self.assertTrue(result["torque_off_confirmed"])
                elif fault == "frozen":
                    self.assertEqual(result["reason"], "policy_tracking_error_growing")
                    self.assertTrue(result["torque_off_confirmed"])
                elif fault == "expired_ticket":
                    self.assertEqual(result["reason"], "policy_command_accept_timeout")
                    self.assertIsNone(driver._diag_accepted_ticket)
                elif fault == "sensor_loss":
                    self.assertEqual(result["reason"], "joint_feedback_timeout")
                    self.assertTrue(result["torque_off_confirmed"])
                else:
                    self.assertFalse(result["torque_off_confirmed"])
                    self.assertEqual(driver._diag_reason, "heartbeat_timeout")
                    self.assertFalse(bus.enabled)

    def test_policy_startup_failure_stops_the_armed_session(self):
        outside = [0.32560657, -1.29477148, 1.12293191, 1.26440487, .04570705, .2]
        np.testing.assert_allclose(tcp_pose(outside)[0], [.16, -.0413, .05741], atol=1e-6)
        for fault, expected in (
            ("profile", "driver_control_profile_mismatch"),
            ("sensor", "startup_timeout_waiting_for_feedback_or_armed_driver"),
            ("workspace", "tcp_outside_workspace"),
        ):
            with self.subTest(fault=fault):
                state = dict(session="armed-test", state="armed", policy_control=True, ticket="ticket",
                             ready_for_target=True, applied_rad=Q.tolist(),
                             control_sha256="wrong" if fault == "profile" else self.profile.digest)
                stop = Mock(side_effect=lambda: state.update(state="disarmed", reason="manual_stop"))
                send, action = Mock(), Mock()

                def read(topic):
                    if topic == STATUS_TOPIC:
                        value = state
                    elif topic == JOINT_TOPIC and fault != "sensor":
                        value = outside if fault == "workspace" else Q
                    else:
                        return None
                    return Feedback(self.clock.now().nanoseconds, self.clock.monotonic(), value)

                transport = SimpleNamespace(
                    spin=lambda timeout=.02: setattr(self.clock, "seconds", self.clock.seconds + timeout),
                    read=read, only_guarded_driver=lambda: True, send_target=send, request_stop=stop,
                )
                result = run_stream(transport, self.profile, action, execute=True, duration=.1,
                                    clock=self.clock.monotonic, emit=lambda _: None)
                self.assertEqual(result["reason"], expected)
                self.assertTrue(result["torque_off_confirmed"])
                stop.assert_called_once()
                send.assert_not_called()
                action.assert_not_called()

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
