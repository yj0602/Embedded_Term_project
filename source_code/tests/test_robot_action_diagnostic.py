"""Offline checks with the unchanged Week9 controller and a simulated servo bus."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from pick_place_sac.arm_io_feedback import ArmWatchdogMixin, AppliedTargetBus, COMM_TIMEOUT_S, DEFAULT_CONTROL
from pick_place_sac.record_robot_feedback import APPLIED_TARGET_TOPIC, JOINT_NAMES, JOINT_TOPIC
from pick_place_sac.robot_action_diagnostic import Feedback, READY_RAD, READY_TOL_RAD, ready_path_checker, run_ready
from pick_place_sac.ros_policy_candidate import run_stream


class SimClock:
    seconds = 100.

    def monotonic(self):
        return self.seconds

    def now(self):
        return SimpleNamespace(to_msg=lambda: None)


class RosNode:
    create_publisher = Mock()
    create_subscription = Mock()
    create_service = Mock()
    create_timer = Mock()
    destroy_timer = Mock()
    get_logger = Mock()

    def __init__(self, _name):
        self.clock = SimClock()

    def get_clock(self):
        return self.clock


class ServoBus(AppliedTargetBus):
    """Quantize commands using the course conversion and simulate encoder motion."""

    def __init__(self, codec, start):
        super().__init__(codec, JOINT_NAMES)
        self.q = np.asarray(self._sent_positions(start))
        self.enabled = self.frozen = False
        self.applied = None
        self.writes = []
        self.report = lambda target: setattr(self, "applied", target)
        codec.write_positions = self.write
        codec.disable_torque = lambda: setattr(self, "enabled", False)
        codec.enable_torque_at_current_pose = self.enable
        codec.read_positions = lambda: self.q.tolist()

    def enable(self, _speed, _accel):
        self.enabled = True
        return self.q.tolist()

    def write(self, raw, speed, acceleration):
        assert self.enabled
        self.writes.append((np.asarray(raw), speed, acceleration))
        sent = np.asarray(self._sent_positions(raw))
        if not self.frozen:
            moving = np.abs(sent - self.q) > 5 * (2 * np.pi / self.bus.config.ticks_per_rev)
            self.q = np.where(moving, sent, self.q)

    def verify_torque_off(self):
        assert not self.enabled


class LocalWeek9:
    def __init__(self, testcase):
        root = Path(__file__).resolve().parents[2] / "reference_labs/week09/source_code"
        if not root.is_dir():
            testcase.skipTest("Week9 reference checkout unavailable")
        hardware = runpy.run_path(str(root / "hardware_interface.py"))
        config = hardware["load_joint_config"](str(root / "joints.yaml"))
        codec = hardware["FeetechBus"].__new__(hardware["FeetechBus"])
        codec.config = config
        self.bus = ServoBus(codec, READY_RAD + [.02, .05, -.05, .02, 0., 0.])
        self.clock = SimClock()
        self.control = yaml.safe_load(DEFAULT_CONTROL.read_text(encoding="utf-8"))
        messages = SimpleNamespace(JointState=Mock)
        services = SimpleNamespace(SetBool=SimpleNamespace(Request=Mock, Response=Mock))
        modules = {
            "week09_fixture.hardware_interface": SimpleNamespace(
                FeetechBus=type(codec), JointConfig=type(config), load_joint_config=hardware["load_joint_config"]),
            "ament_index_python.packages": SimpleNamespace(get_package_share_directory=Mock()),
            "rclpy": Mock(), "rclpy.node": SimpleNamespace(Node=RosNode),
            "rclpy.clock": SimpleNamespace(Clock=Mock(), ClockType=SimpleNamespace(STEADY_TIME=1)),
            "rclpy.executors": SimpleNamespace(ExternalShutdownException=RuntimeError),
            "sensor_msgs.msg": messages, "std_srvs.srv": services,
        }
        testcase.enterContext(patch.dict(sys.modules, modules))
        testcase.enterContext(patch("pick_place_sac.arm_io_feedback.time", self.clock))
        course = runpy.run_path(str(root / "arm_io.py"), run_name="week09_fixture.arm_io")["ArmIoNode"]
        course._control_step.__globals__["time"] = self.clock

        class Driver(ArmWatchdogMixin, course):
            pass

        self.driver = Driver(self.bus, config, workspace=self.control["tcp_workspace_m"])
        self.driver._read_and_publish()
        self.next_read = self.clock.seconds + 1. / config.publish_hz
        self.next_write = self.clock.seconds + 1. / config.control_hz
        self.read_period, self.write_period = 1. / config.publish_hz, 1. / config.control_hz
        self.commands, self.torque_requests = [], []
        self.missing_reads = False

    def only_arm_driver(self):
        return True

    def set_torque(self, enabled):
        self.torque_requests.append(enabled)
        result = self.driver._on_set_torque(SimpleNamespace(data=enabled), SimpleNamespace())
        if not result.success:
            raise RuntimeError(result.message)
        return result.message

    def send_target(self, position):
        self.commands.append(np.asarray(position))
        self.driver._on_target(SimpleNamespace(name=JOINT_NAMES, position=position))

    def spin(self, timeout=.02):
        end = self.clock.seconds + timeout
        while min(self.next_read, self.next_write) <= end:
            self.clock.seconds = min(self.next_read, self.next_write)
            if self.clock.seconds == self.next_read:
                if not self.missing_reads:
                    self.driver._read_and_publish()
                self.next_read += self.read_period
            if self.clock.seconds == self.next_write:
                self.driver._control_step()
                self.next_write += self.write_period
        self.clock.seconds = end

    def read(self, topic):
        value = self.driver._measured if topic == JOINT_TOPIC else self.bus.applied
        arrived = self.bus.last_read_s
        if value is None or self.clock.seconds - arrived >= COMM_TIMEOUT_S:
            return None
        stamp = round(arrived * 1e9)
        return Feedback(stamp, arrived, value, stamp)


class Week9ControlTests(unittest.TestCase):
    def test_ready_uses_absolute_target_and_week9_interpolation(self):
        io = LocalWeek9(self)
        first = io.bus.q.copy()
        summary = run_ready(io, ready_path_checker(io.control), execute=True, clock=io.clock.monotonic)
        self.assertEqual(summary["status"], "settled", summary)
        self.assertLessEqual(summary["max_ready_error_rad"], READY_TOL_RAD)
        self.assertTrue(summary["torque_off_confirmed"])
        self.assertEqual(io.torque_requests, [True, False])
        self.assertGreater(len(io.commands), 1)
        np.testing.assert_allclose(io.commands, np.broadcast_to(READY_RAD, (len(io.commands), 6)))
        raw = [first, *(q for q, _, _ in io.bus.writes)]
        limits = np.asarray(list(io.driver._config.max_vel_rad_s.values())) * io.write_period
        self.assertTrue(np.all(np.abs(np.diff(raw, axis=0)) <= limits + 1e-10))
        self.assertEqual({pair[1:] for pair in io.bus.writes}, {(3000, 30)})

    def test_action_stream_keeps_sending_with_lagging_encoders(self):
        io = LocalWeek9(self)
        io.bus.frozen = True  # Target writes continue even if measured positions never follow.
        action = [0., 0., 0., .4, 0., -.4]
        rows = []
        result = run_stream(io, io.control, lambda *_: action, execute=True, duration=1.,
                            emit=rows.append, clock=io.clock.monotonic)
        self.assertEqual(result["reason"], "completed", result)
        self.assertGreater(result["commands_sent"], 20)
        self.assertTrue(result["torque_off_confirmed"])
        self.assertGreater(abs(rows[0]["goal_rad"][4] - rows[0]["measured_rad"][4]), .04)
        self.assertEqual(len({tuple(row["measured_rad"]) for row in rows[:-1]}), 1)

    def test_watchdog_stops_on_command_loss_and_rejects_further_motion(self):
        io = LocalWeek9(self)
        io.set_torque(True)
        io.send_target(READY_RAD)
        for _ in range(6):
            io.spin(.1)
            # An invalid position is rejected by Week9 and cannot extend its motion window.
            io.send_target([99., *READY_RAD[1:]])
        self.assertFalse(io.bus.enabled)
        self.assertIsNone(io.bus.applied)
        writes = len(io.bus.writes)
        io.send_target(READY_RAD)
        io.spin(.1)
        self.assertEqual(len(io.bus.writes), writes)

    def test_watchdog_stops_when_encoder_feedback_is_lost(self):
        io = LocalWeek9(self)
        io.set_torque(True)
        io.missing_reads = True
        for _ in range(20):
            io.send_target(READY_RAD)
            io.spin(.04)
        self.assertFalse(io.bus.enabled)
        self.assertIsNone(io.bus.applied)

    def test_preflight_rejects_workspace_and_worktable(self):
        check = ready_path_checker(yaml.safe_load(DEFAULT_CONTROL.read_text(encoding="utf-8")))
        with self.assertRaisesRegex(ValueError, "tcp_outside_workspace"):
            check(np.array([0., 0., 0., 0., 0., .2]))
        with self.assertRaisesRegex(ValueError, "ready_pose_modeled_worktable_contact"):
            check(np.array([-.16244, 1.37782, -.2562, -1.48756, 1.10822, 1.63139]))

    def test_emergency_service_clears_target_and_verifies_torque_off(self):
        io = LocalWeek9(self)
        io.set_torque(True)
        io.send_target(READY_RAD)
        self.assertEqual(io.set_torque(False), "manual_stop")
        writes = len(io.bus.writes)
        io.spin(.2)
        self.assertFalse(io.bus.enabled)
        self.assertFalse(io.driver._targets)
        self.assertEqual(len(io.bus.writes), writes)


if __name__ == "__main__":
    unittest.main()
