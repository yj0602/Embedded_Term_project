from contextlib import closing
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import SubprocVecEnv

from pick_place_sac.sensor36 import make_env
from pick_place_sac.train_sensor36_sac import make_worker, parallel_settings


BUNDLE = Path("policies/sensor36_final")
CONTROL, CALIBRATION = BUNDLE / "policy_control.yaml", BUNDLE / "calibration.json"


class ShortWorker(gym.Wrapper):
    def set_reward_history(self):
        reward = self.unwrapped.improved_reward
        reward.best_height = .5
        reward.grasp_paid = True
        reward.close_cost = .20
        reward.interference_cost = .30


def short_worker(path, rank):
    env = make_worker(CONTROL, CALIBRATION, "improved_v2", 5, path, rank)
    env.unwrapped._max_ticks = (rank + 1) * env.unwrapped._control_ticks
    return ShortWorker(env)


class Sensor36CurriculumTest(unittest.TestCase):
    def test_curriculum_preserves_official_start_and_spaces(self):
        with closing(make_env(CONTROL, CALIBRATION, reward="improved_v2")) as official:
            expected, initial = official.reset(seed=64212)
            for stage in range(1, 6):
                with self.subTest(stage=stage), closing(make_env(
                        CONTROL, CALIBRATION, reward="improved_v2", training_stage=stage)) as env:
                    obs, info = env.reset(seed=64212)
                    self.assertTrue(env.observation_space.contains(obs))
                    self.assertEqual(env.action_space.shape, (6,))
                    self.assertFalse(info["cube_other_contacts"])
                    self.assertFalse(env.robot.contacts()["interference"])
                    self.assertFalse(env.tracker.grasped or env.tracker.lifted)
                    self.assertEqual(env.max_physics_time_s, 30.)
                    if stage <= 3:
                        np.testing.assert_allclose(info["initial_spawn"], [.300, 0, 0])
                    if stage == 4:
                        np.testing.assert_allclose(info["initial_spawn"], [*initial["initial_spawn"][:2], 0.])
                    if stage >= 3:
                        np.testing.assert_array_equal(env.controller.joint_positions(), official.controller.joint_positions())
                    if stage == 5:
                        self.assertEqual(info["initial_spawn"], initial["initial_spawn"])
                        np.testing.assert_array_equal(obs, expected)

    def test_parallel_schedule_preserves_update_ratio(self):
        for count in (1, 2, 3, 4, 6, 8):
            settings, batch = parallel_settings(count)
            self.assertEqual(settings["train_freq"] * count, batch)
            self.assertEqual(4 * settings["gradient_steps"], batch)
            self.assertEqual(settings["learning_starts"] % batch, 0)

    def test_workers_seed_and_reset_independently(self):
        with TemporaryDirectory() as directory:
            workers = [partial(short_worker, Path(directory), rank) for rank in range(2)]
            with closing(SubprocVecEnv(workers, start_method="spawn")) as env:
                env.seed(64215)
                initial = env.reset()
                self.assertEqual([info["worker_seed"] for info in env.reset_infos], [64215, 64216])
                self.assertNotEqual(env.reset_infos[0]["initial_spawn"], env.reset_infos[1]["initial_spawn"])
                env.seed(64215)
                np.testing.assert_array_equal(env.reset(), initial)
                env.env_method("set_reward_history")
                _, rewards, dones, infos = env.step(np.zeros((2, 6), dtype=np.float32))
                np.testing.assert_array_equal(dones, [True, False])
                for reward, info in zip(rewards, infos, strict=True):
                    self.assertAlmostEqual(reward, sum(info["reward_terms"].values()), places=6)
                reset, active = env.get_attr("improved_reward")
                self.assertFalse(reset.grasp_paid)
                self.assertEqual((reset.best_height, reset.close_cost, reset.interference_cost), (0., 0., 0.))
                self.assertTrue(active.grasp_paid)
                self.assertEqual((active.best_height, active.close_cost, active.interference_cost), (.5, .20, .30))
                self.assertEqual(env.reset_infos[0]["worker_seed"], 64215)


if __name__ == "__main__":
    unittest.main()
