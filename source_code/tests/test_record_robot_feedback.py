from types import SimpleNamespace
import unittest

from pick_place_sac.record_robot_feedback import (
    AppliedTargetHistory, JOINT_NAMES, MAX_TARGET_AGE_NS, joint_fields,
)


START_NS = 1_800_000_000_100_000_000
GOAL = [0.1, -0.2, 0.3, -0.4, 0.5, 0.6]


def joint_message(stamp_ns, positions, names=JOINT_NAMES):
    sec, nanosec = divmod(stamp_ns, 1_000_000_000)
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec)),
        name=names, position=positions, velocity=[], effort=[],
    )


class AppliedTargetHistoryTests(unittest.TestCase):
    def setUp(self):
        self.targets = AppliedTargetHistory()

    def test_joint_fields_attach_sets_in_joint_order_without_replacing_measurement(self):
        self.targets.add(joint_message(START_NS, GOAL[::-1], JOINT_NAMES[::-1]))
        state = joint_message(START_NS + 10_000_000, [1.0] * 6)
        record = joint_fields(state, self.targets)
        self.assertEqual(record["last_applied_target_rad"], GOAL)
        self.assertEqual(record["last_applied_target_stamp_ns"], START_NS)
        self.assertEqual(record["joint_position_rad"], [1.0] * 6)
        self.assertIsNone(record["joint_velocity_rad_s"])

    def test_future_setpoint_never_replaces_the_previous_setpoint(self):
        self.targets.add(joint_message(START_NS + 50_000_000, [0.0] * 6))
        self.targets.add(joint_message(START_NS, GOAL))
        self.assertEqual(self.targets.at(START_NS + 20_000_000), (GOAL, START_NS))
        self.assertEqual(self.targets.at(START_NS - 1), (None, None))

    def test_stale_setpoint_and_missing_driver_produce_null_fields(self):
        self.targets.add(joint_message(START_NS, GOAL))
        self.assertEqual(self.targets.at(START_NS + MAX_TARGET_AGE_NS), (GOAL, START_NS))
        sample = joint_message(START_NS + MAX_TARGET_AGE_NS + 1, [1.0] * 6)
        for record in (joint_fields(sample, self.targets), joint_fields(sample)):
            self.assertIsNone(record["last_applied_target_rad"])
            self.assertIsNone(record["last_applied_target_stamp_ns"])

    def test_invalidation_prevents_fallback_to_older_goal(self):
        self.targets.add(joint_message(START_NS, GOAL))
        stopped = START_NS + 50_000_000
        self.targets.add(joint_message(stopped, []))
        self.targets.add(joint_message(stopped, GOAL))
        self.assertEqual(self.targets.at(stopped - 1), (GOAL, START_NS))
        self.assertEqual(self.targets.at(stopped), (None, None))

    def test_bad_header_is_ignored_and_bad_joint_names_invalidate(self):
        self.targets.add(joint_message(0, GOAL))
        self.assertEqual(self.targets.at(1), (None, None))
        self.targets.add(joint_message(START_NS, GOAL))
        self.targets.add(joint_message(START_NS + 1, GOAL, ["unknown"] * 6))
        self.assertEqual(self.targets.at(START_NS + 2), (None, None))


if __name__ == "__main__":
    unittest.main()
