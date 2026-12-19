import unittest
from pathlib import Path

import numpy as np

from pick_place_sac.real_servo import LOG_FIT, attach, parse_condition
from pick_place_sac.sensor36 import make_env
from pick_place_sac.sim_video import OFFICIAL_SERVO, servo_condition

POLICY = Path(__file__).resolve().parents[1] / "policies" / "sensor36_servo2_sac"


class RealServoConditionTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_condition(LOG_FIT), dict(lag_s=.04, deadband_ticks=6, lift_sag_rad=0.,
                                                        response_scale=1.3, sag_scale=1.))
        self.assertEqual(parse_condition("0:0:0"), dict(lag_s=0., deadband_ticks=0, lift_sag_rad=0.,
                                                        response_scale=0., sag_scale=0.))
        for bad in ("0:0", "0:6.5:0", "-0.04:6:0", "0:0:0:1:1:1"):
            with self.assertRaises(ValueError):
                parse_condition(bad)


class OfficialVideoConditionTest(unittest.TestCase):
    def test_official_condition_is_fixed(self):
        self.assertEqual(OFFICIAL_SERVO, "0.04:6:0:1.3:1")
        self.assertEqual(servo_condition(True), OFFICIAL_SERVO)
        self.assertEqual(servo_condition(True, OFFICIAL_SERVO), OFFICIAL_SERVO)
        for other in ("0:0:0", "0.08:7:0:1.8:1.5"):
            with self.assertRaises(ValueError):
                servo_condition(True, other)
        self.assertEqual(servo_condition(False), "0:0:0")
        self.assertEqual(servo_condition(False, "0.08:7:0:1.8:1.5"), "0.08:7:0:1.8:1.5")


class RealServoEnvTest(unittest.TestCase):
    def rollout(self, condition, seed=22101, steps=40):
        env = make_env(POLICY / "policy_control.yaml", POLICY / "calibration.json")
        try:
            servo = attach(env, condition)
            env.reset(seed=seed)
            action = np.array([.5, 0., -.3, 0., 0., 0.], dtype=np.float32)
            for _ in range(steps):
                env.step(action)
            return servo, env.controller.joint_positions().copy()
        finally:
            env.close()

    def test_zero_condition_leaves_env_unchanged(self):
        servo, _ = self.rollout("0:0:0", steps=1)
        self.assertIsNone(servo)

    def test_fixed_condition_is_repeatable_and_lags(self):
        servo, first = self.rollout(LOG_FIT)
        self.assertTrue(servo.active)
        _, second = self.rollout(LOG_FIT)
        np.testing.assert_array_equal(first, second)   # no randomness: the same Seed gives the same trial
        _, plain = self.rollout("0:0:0")
        self.assertGreater(np.abs(first - plain).max(), 1e-3)


if __name__ == "__main__":
    unittest.main()
