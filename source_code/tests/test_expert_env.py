"""Regression checks for the isolated simulator expert."""

import unittest

import numpy as np

from pick_place_sac.expert_env import ExpertPickPlaceEnv
from pick_place_sac.policy_env import PolicyPickPlaceEnv


class ExpertEnvironmentTests(unittest.TestCase):
    def test_expert_uses_the_same_ready_pose_physics_and_scoring(self):
        stock = PolicyPickPlaceEnv(control_period_s=.04)
        expert = ExpertPickPlaceEnv(control_period_s=.04, calibration={"contact_height_band_m": [.011, .0147]})
        try:
            spawn = {"diagnostic_spawn": [.3, 0., 0.]}
            standard_obs, stock_info = stock.reset(seed=25000, options=spawn)
            expert_obs, expert_info = expert.reset(seed=25000, options=spawn)
            self.assertEqual(standard_obs.shape, (33,))
            self.assertTrue(expert.observation_space.contains(expert_obs))
            self.assertEqual(stock_info["initial_spawn"], expert_info["initial_spawn"])
            self.assertEqual(expert_info["cube_other_contacts"], ())
            self.assertEqual(expert.max_physics_time_s, 30.0)
            self.assertEqual(expert.success_hold_time_s, 2.0)
            for a in ([0, 0, .3, 0, .3, -.2], [.2, -.1, .1, -.1, .2, .36],
                      [0, 0, 0, 0, 0, -.9]):
                action = np.asarray(a, dtype=np.float32)
                _, _, stop_a, timeout_a, info_a = stock.step(action)
                obs_b, _, stop_b, timeout_b, info_b = expert.step(action)
                self.assertTrue(expert.observation_space.contains(obs_b))
                np.testing.assert_array_equal(expert.data.qpos, stock.data.qpos)
                np.testing.assert_array_equal(info_b["command"]["targets_rad"], info_a["command"]["targets_rad"])
                self.assertEqual((stop_a, timeout_a, info_a["is_success"]),
                                 (stop_b, timeout_b, info_b["is_success"]))
        finally:
            expert.close()
            stock.close()

    def test_expert_randomizes_spawns_reproducibly_from_the_ready_pose(self):
        expert = ExpertPickPlaceEnv(control_period_s=.04, spawn_radius=np.array([.003, .003, .04]))
        try:
            first, info = expert.reset(seed=25001)
            other, other_info = expert.reset(seed=25002)
            repeat, repeat_info = expert.reset(seed=25001)
            self.assertNotEqual(info["initial_spawn"], other_info["initial_spawn"])
            self.assertEqual(info["initial_spawn"], repeat_info["initial_spawn"])
            np.testing.assert_array_equal(first, repeat)
            np.testing.assert_array_equal(expert.controller.joint_positions(), expert._ready_qpos)
        finally:
            expert.close()


if __name__ == "__main__":
    unittest.main()
