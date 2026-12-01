"""Actor observations, comparison rewards and the physical episode boundary."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gymnasium as gym
import mujoco
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.env_checker import check_env
import yaml

from pick_place_sac.action_control import DEFAULT_POLICY_CONFIG
from pick_place_sac.diagnose_grasp import TRIALS
from pick_place_sac.diagnose_policy_task import replay
from pick_place_sac.observation import CubeDetection
from pick_place_sac.policy_env import PolicyPickPlaceEnv
from pick_place_sac.reward import PickPlaceReward, RewardState


class MockDetector:
    detection = None

    def detect(self):
        return self.detection


class PolicyEnvTests(unittest.TestCase):
    def make_env(self, **kwargs):
        env = PolicyPickPlaceEnv(**kwargs)
        self.addCleanup(env.close)
        return env

    def assert_valid_observation(self, env, obs):
        self.assertEqual(obs.shape, (33,))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(np.isfinite(obs).all())
        self.assertTrue(env.observation_space.contains(obs))

    def test_sb3_contract_and_sac_construction_without_learning(self):
        env = self.make_env()
        self.assertEqual(env.action_space.shape, (6,))
        self.assertEqual(env.control_period_s, 0.01)
        check_env(env, skip_render_check=True)
        model = SAC("MlpPolicy", env, device="cpu", buffer_size=32, policy_kwargs={"net_arch": [16, 16]})
        self.assertEqual(model.num_timesteps, 0)

    def test_camera_observations_in_seeded_start_and_random_actions(self):
        for dim in (5, 6):
            env = self.make_env(action_dim=dim)
            env.action_space.seed(112)
            for seed in range(10):
                obs, _ = env.reset(seed=seed)
                self.assert_valid_observation(env, obs)
                self.assertEqual(obs[30], 1.0)
                for _ in range(30):
                    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
                    self.assert_valid_observation(env, obs)
                    self.assertTrue(np.isfinite(reward))
                    self.assertAlmostEqual(reward, sum(info["reward_terms"].values()))
                    if terminated or truncated:
                        break

    def test_detector_loss_does_not_expose_cube_truth(self):
        detector = MockDetector()
        env = self.make_env(detector=detector)
        no_detection, _ = env.reset(seed=0)
        first_cube, _ = env._state()
        identical, _ = env.reset(seed=1)
        second_cube, _ = env._state()
        self.assertFalse(np.allclose(first_cube, second_cube))
        np.testing.assert_array_equal(no_detection, identical)
        np.testing.assert_array_equal(no_detection[24:28], 0)
        np.testing.assert_array_equal(no_detection[30:32], [0, 1])

        detector.detection = CubeDetection(np.array([0.3, 0.0]), np.pi / 8)
        detected, _ = env.reset(seed=1)
        np.testing.assert_allclose(detected[24:28], [0, 0, 1, 0], atol=1e-6)
        self.assertEqual(detected[30], 1.0)
        detector.detection = None
        for _ in range(round(0.1 / env.control_period_s)):
            lost, *_ = env.step(np.zeros(6, dtype=np.float32))
        np.testing.assert_array_equal(lost[24:28], 0)
        self.assertEqual(lost[30], 0.0)
        self.assertAlmostEqual(float(lost[31]), 1 / 3, places=6)

    def test_expired_camera_frame_does_not_become_fresh_on_repeat(self):
        detector = MockDetector()
        detector.detection = CubeDetection(np.array([0.30, 0.0]), 0.0, captured_at_s=0)
        env = self.make_env(detector=detector)
        obs, _ = env.reset(seed=0)
        self.assertEqual(obs[30], 1)
        for _ in range(round(0.31 / env.control_period_s)):
            obs, *_ = env.step(np.zeros(6, dtype=np.float32))
        np.testing.assert_array_equal(obs[24:28], 0)
        np.testing.assert_array_equal(obs[30:32], [0, 1])

    def test_reward_mode_does_not_change_physics(self):
        basic = self.make_env(reward_mode="basic")
        shaped = self.make_env(reward_mode="shaped")
        np.testing.assert_array_equal(basic.reset(seed=7)[0], shaped.reset(seed=7)[0])
        rng = np.random.default_rng(1)
        for _ in range(15):
            action = rng.uniform(-0.3, 0.3, 6).astype(np.float32)
            first, reward, done, truncated, info = basic.step(action)
            other, reward_shaped, done_shaped, trunc_shaped, shaping = shaped.step(action)
            np.testing.assert_array_equal(first, other)
            np.testing.assert_array_equal(basic.data.qpos, shaped.data.qpos)
            self.assertEqual((done, truncated), (done_shaped, trunc_shaped))
            self.assertEqual(info["reward_mode"], "basic")
            self.assertEqual(shaping["reward_mode"], "shaped")
            self.assertEqual(reward, sum(info["reward_terms"].values()))
            self.assertEqual(reward_shaped, sum(shaping["reward_terms"].values()))
            self.assertNotIn("grasp", info["reward_terms"])
            self.assertIn("grasp", shaping["reward_terms"])

    def test_timeout_and_unsafe_failure_are_distinct(self):
        env = self.make_env(detector=MockDetector())
        action = np.zeros(6, dtype=np.float32)
        action[-1] = np.interp(0.2, env.controller.gripper_range, [-1.0, 1.0])
        env.reset(seed=4)
        for _ in range(round(30 / env.control_period_s)):
            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["end_reason"], "time_limit")
        self.assertAlmostEqual(info["physics_time_s"], 30.0)
        self.assertLess(info["reward_terms"]["timeout"], 0)
        with self.assertRaises(gym.error.ResetNeeded):
            env.step(action)

        env.reset(seed=4)
        # Set a boundary fixture. The normal environment has no state-injection action.
        idx = env._cube_qpos
        env.data.qpos[idx:idx + 3] = env._base_to_world([0.65, 0.0, 0.02])
        mujoco.mj_forward(env.model, env.data)
        _, _, terminated, truncated, info = env.step(action)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertFalse(info["is_success"])
        self.assertTrue(info["is_failure"])
        self.assertEqual(info["end_reason"], "cube_out_of_board")
        self.assertLess(info["reward_terms"]["failure"], 0)

        env.reset(seed=4)
        env.data.qpos[idx:idx + 3] = env._base_to_world([0.30, 0.0, env.surface_z_m - 0.10])
        mujoco.mj_forward(env.model, env.data)
        _, _, terminated, truncated, info = env.step(action)
        self.assertEqual((terminated, truncated), (True, False))
        self.assertEqual(info["end_reason"], "cube_fallen")

    def test_loaded_replay_completes_through_policy_step(self):
        with TemporaryDirectory() as folder:
            result = replay(TRIALS[0], Path(folder))
        self.assertTrue(result["success"], result)
        self.assertTrue(all(result[key] for key in ("grasped", "lifted", "carried", "placed", "inside")))
        self.assertFalse(result["robot_cube_contact"])
        self.assertAlmostEqual(result["max_hold_s"], 2.0)
        self.assertLessEqual(result["time_s"], 30.0)
        self.assertEqual(result["ik_rejected_steps"], 0)
        self.assertEqual(result["interference_steps"], 0)


class RewardTests(unittest.TestCase):
    def test_milestones_and_hold_progress_cannot_be_farmed_by_repetition(self):
        config = yaml.safe_load(DEFAULT_POLICY_CONFIG.read_text(encoding="utf-8"))["reward"]
        before = RewardState(0.05, 0.1, 0.4, 0.0, 0.06, 0.0, False, False, False, False, False)
        after = replace(before, grasped=True, lifted=True, carried=True, placed=True, held_s=1.0)
        reward = PickPlaceReward(config, "shaped")
        _, once = reward.evaluate(before, after, elapsed_s=0.01, success=False,
                                  failure=False, timeout=False, interference=set())
        _, repeated = reward.evaluate(after, after, elapsed_s=0.01, success=False,
                                      failure=False, timeout=False, interference=set())
        for term in ("grasp", "lift", "carry", "place", "hold_progress"):
            self.assertGreater(once[term], 0)
            self.assertEqual(repeated[term], 0)
