"""Check the curriculum and the offline handoff path."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from stable_baselines3 import SAC

from pick_place_sac.dry_run import observation_from_feedback, preview_command
from pick_place_sac.env import ROBOT_JOINTS
from pick_place_sac.inference import CONTRACT, SACInference
from pick_place_sac.pipeline import make_environment


class SacPipelineTests(unittest.TestCase):
    def make_env(self, mode):
        env = make_environment(spawn_mode=mode, fixed_spawn=[0.3, 0.0, 0.0],
                               reward_mode="shaped", policy_config_path=None)
        self.addCleanup(env.close)
        return env

    def test_curriculum_applies_only_to_fixed_wrapper(self):
        fixed, random = (self.make_env(mode) for mode in ("fixed", "random"))
        positions = []
        for seed in (0, 9):
            obs, info = fixed.reset(seed=seed)
            self.assertEqual(info["reward_mode"], "shaped")
            self.assertEqual(obs.shape, (33,))
            state, _ = fixed.unwrapped._state()
            np.testing.assert_allclose(state[[0, 1, 3]], [0.3, 0.0, 0.0], atol=1e-9)
            random.reset(seed=seed)
            positions.append(random._state()[0])
        self.assertFalse(np.allclose(*positions))

    def test_saved_actor_and_recorded_dry_run(self):
        fixed = self.make_env("fixed")
        obs, _ = fixed.reset(seed=0)
        env = fixed.unwrapped
        model = SAC("MlpPolicy", fixed, device="cpu", buffer_size=16, seed=0,
                    policy_kwargs={"net_arch": [8, 8]})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy.zip"
            model.save(path)
            with self.assertRaisesRegex(ValueError, "required contract"):
                SACInference(path)
            model.pick_place_contract = CONTRACT
            model.save(path)
            policy = SACInference(path)
        expected, _ = model.predict(obs, deterministic=True)
        np.testing.assert_array_equal(policy.predict(obs), expected)
        for bad in (np.zeros((1, 33)), np.ones(32), np.full(33, np.nan), np.full(33, 1.000001)):
            with self.assertRaises(ValueError):
                policy.predict(bad)

        ctl = env.controller
        feedback = {
            "episode_time_s": 0.10,
            "joint_position_rad": ctl.joint_positions().tolist(),
            "joint_velocity_rad_s": env.data.qvel[ctl.qvel_index].tolist(),
            "last_applied_target_rad": env.data.ctrl[ctl.actuators].tolist(),
            "cube_detection": {"plane_xy_m": [0.30, 0.0], "yaw_rad": 0.0, "captured_at_s": 0.05},
        }
        recorded_obs = observation_from_feedback(env, feedback)
        np.testing.assert_allclose(recorded_obs[24:28], [0, 0, 0, 1], atol=1e-6)
        self.assertEqual(recorded_obs[30], 1)
        self.assertAlmostEqual(float(recorded_obs[31]), 0.05 / 0.30)
        snapshot = env.data.qpos.copy()
        velocities = env.data.qvel.copy()
        preview = preview_command(policy, env, recorded_obs)
        np.testing.assert_array_equal(env.data.qpos, snapshot)
        np.testing.assert_array_equal(env.data.qvel, velocities)
        self.assertEqual(preview["physics_time_s"], 0.0)
        self.assertFalse(preview["hardware_output"])
        self.assertEqual(tuple(preview["joint_target_rad"]), ROBOT_JOINTS)
