import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from pick_place_sac.arm_io_feedback import AppliedTargetBus, load_worktable_z_mm
from pick_place_sac.record_robot_feedback import JOINT_NAMES


class FakeBus:
    def __init__(self, events):
        self.events = events
        self.write_fails = False
        self.enable_fails = False
        self.disable_fails = False

    def rad_to_tick(self, name, angle):
        return round(angle * 100)

    def tick_to_rad(self, name, tick):
        return tick / 100

    def write_positions(self, positions, speed, acceleration):
        self.events.append(("write", list(positions), speed, acceleration))
        if self.write_fails:
            raise RuntimeError("serial write failed")

    def enable_torque_at_current_pose(self, speed, acceleration):
        self.events.append(("enable", speed, acceleration))
        if self.enable_fails:
            raise RuntimeError("enable failed")
        return [0.25] * 6

    def disable_torque(self):
        self.events.append(("disable",))
        if self.disable_fails:
            raise RuntimeError("disable failed")


class AppliedTargetBusTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.delegate = FakeBus(self.events)
        self.bus = AppliedTargetBus(self.delegate, JOINT_NAMES)
        self.bus.report = lambda values: self.events.append(("feedback", values))

    def test_shared_worktable_setting_defaults_to_mujoco_floor(self):
        from pick_place_sac.env import PickPlaceEnv

        with TemporaryDirectory() as directory:
            config = Path(directory) / "pick_place_config.yaml"
            config.write_text("robot:\n  worktable_z_mm: null\n", encoding="utf-8")
            with PickPlaceEnv() as env:
                self.assertAlmostEqual(load_worktable_z_mm(path=config), env.surface_z_m * 1000)
            for value in ("true", ".nan", ".inf", '"-4.75"'):
                with self.subTest(value=value):
                    config.write_text(f"robot:\n  worktable_z_mm: {value}\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "robot.worktable_z_mm"):
                        load_worktable_z_mm(path=config)
            config.write_text("robot:\n  worktable_z_mm: -4.75\n", encoding="utf-8")
            self.assertEqual(load_worktable_z_mm(path=config), -4.75)

    def test_arm_gain_is_set_on_the_five_arm_servos(self):
        registers = {}
        packet = SimpleNamespace(
            write1ByteTxRx=lambda servo, address, value: registers.__setitem__((servo, address), value),
            read1ByteTxRx=lambda servo, address: (registers[servo, address], 0, 0))
        self.delegate._controller = SimpleNamespace(packet_handler=packet)
        self.delegate.config = SimpleNamespace(servo_id={name: i for i, name in enumerate(JOINT_NAMES, 1)})
        self.bus.set_arm_gain()
        self.assertEqual(registers, {(i, a): v for i in range(1, 6) for a, v in ((55, 1), (21, 32))})

    def test_feedback_follows_successful_write_and_uses_transmitted_ticks(self):
        targets = [0.0, -0.216, 0.357, 0.18, 0.084, 0.612]
        self.bus.write_positions(targets, 30, 4)
        self.assertEqual(self.events, [
            ("write", targets, 30, 4),
            ("feedback", [0.0, -0.22, 0.36, 0.18, 0.08, 0.61]),
        ])

    def test_write_failure_invalidates_feedback_and_preserves_the_error(self):
        self.delegate.write_fails = True
        with self.assertRaisesRegex(RuntimeError, "serial write failed"):
            self.bus.write_positions([0.0] * 6, 30, 4)
        self.assertEqual(self.events[-1], ("feedback", None))

    def test_torque_service_reports_initial_hold_then_invalidates_when_released(self):
        self.assertEqual(self.bus.enable_torque_at_current_pose(30, 4), [0.25] * 6)
        self.bus.disable_torque()
        self.assertEqual(self.events, [
            ("enable", 30, 4), ("feedback", [0.25] * 6),
            ("disable",), ("feedback", None),
        ])

    def test_torque_errors_invalidate_feedback(self):
        self.delegate.enable_fails = self.delegate.disable_fails = True
        with self.assertRaisesRegex(RuntimeError, "enable failed"):
            self.bus.enable_torque_at_current_pose(30, 4)
        self.assertEqual(self.events[-1], ("feedback", None))
        with self.assertRaisesRegex(RuntimeError, "disable failed"):
            self.bus.disable_torque()
        self.assertEqual(self.events[-1], ("feedback", None))

    def test_hold_requires_goal_and_torque_readback_from_each_servo(self):
        packet = Mock()
        packet.read1ByteTxRx.return_value = (1, 0, 0)
        packet.readTxRx.return_value = ([25, 0], 0, 0)
        self.delegate._controller = SimpleNamespace(packet_handler=packet)
        self.delegate.config = SimpleNamespace(servo_id=dict(zip(JOINT_NAMES, range(1, 7))))
        self.bus.verify_hold([.25] * 6)
        self.assertEqual(packet.read1ByteTxRx.call_count, 6)
        self.assertEqual(packet.readTxRx.call_count, 6)
        packet.readTxRx.return_value = ([24, 0], 0, 0)
        with self.assertRaisesRegex(RuntimeError, "held target"):
            self.bus.verify_hold([.25] * 6)


if __name__ == "__main__":
    unittest.main()
