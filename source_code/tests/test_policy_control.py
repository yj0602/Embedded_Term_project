"""Continuous action checks without SAC or privileged feedback."""

import unittest
from unittest.mock import patch
import warnings

from gymnasium.utils.env_checker import check_env
import numpy as np

from pick_place_sac.diagnose_policy import axis_probes
from pick_place_sac.policy_env import PolicyPickPlaceEnv


class PolicyControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.envs = {dim: PolicyPickPlaceEnv(action_dim=dim) for dim in (5, 6)}
        for env in cls.envs.values():
            cls.addClassCleanup(env.close)

    def test_gym_contract_both_modes(self):
        for dim, env in self.envs.items():
            with self.subTest(dim=dim), warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*Box observation space.*infinity")
                check_env(env, skip_render_check=True)
                self.assertEqual(env.action_space.shape, (dim,))

    def test_actions_have_signed_physical_effect(self):
        for dim, env in self.envs.items():
            for row in axis_probes(env, dim):
                with self.subTest(dim=dim, axis=row["axis"], direction=row["direction"]):
                    self.assertTrue(row["direction_matches"], row)
                    self.assertFalse(row["interference"], row)

    def test_changing_cube_and_phase_does_not_change_the_joint_command(self):
        for dim, env in self.envs.items():
            action = np.linspace(-0.3, 0.3, dim)
            env.reset(seed=0)
            first = env.controller.apply(action)
            env.reset(seed=1)
            env.tracker.grasped = env.tracker.lifted = env.tracker.carried = True
            second = env.controller.apply(action)
            with self.subTest(dim=dim):
                np.testing.assert_allclose(first.targets_rad, second.targets_rad, atol=1e-10)

    def test_ik_rejection_holds_arm_but_preserves_policy_gripper_command(self):
        env = self.envs[6]
        env.reset(seed=0)
        previous = env.data.ctrl.copy()
        with patch.object(env.controller, "solve_pose", return_value=(None, 0.02, None)):
            _, _, _, _, info = env.step([0, 0, 1, 0, 0, 1])
        self.assertFalse(info["command"]["accepted"])
        np.testing.assert_array_equal(env.data.ctrl[:5], previous[:5])
        self.assertGreater(env.data.ctrl[5], previous[5])
        self.assertLessEqual(env.data.ctrl[5] - previous[5], env.controller.max_step[5] + 1e-10)

    def test_invalid_action_does_not_write_actuators_or_advance_time(self):
        env = self.envs[6]
        env.reset(seed=0)
        before = env.data.ctrl.copy()
        for action in ([0] * 5, [0, 0, np.nan, 0, 0, 0], [0, 0, 0, 0, 0, 1.1]):
            with self.assertRaises(ValueError):
                env.step(action)
        np.testing.assert_array_equal(env.data.ctrl, before)
        self.assertEqual(env.data.time, 0.0)
