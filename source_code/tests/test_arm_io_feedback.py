import unittest

from pick_place_sac.arm_io_feedback import AppliedTargetBus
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


if __name__ == "__main__":
    unittest.main()
