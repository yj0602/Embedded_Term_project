import unittest

import numpy as np

from pick_place_sac.sensor36 import SIZE, Profile, Sensor36Features, relabel

PROFILE = Profile(workspace=((.18, .42), (-.12, .12), (.006, .12)), joint_low=(-1.,) * 6, joint_high=(1.,) * 6,
                  target_xy=(.39, 0.), period_s=.04)


def frame(*, tcp=(.30, 0., .06), cube=None, age=1., time_left=.9):
    ws = np.asarray(PROFILE.workspace)
    obs = np.zeros(33)
    obs[18:21] = 2 * (np.asarray(tcp) - ws[:, 0]) / (ws[:, 1] - ws[:, 0]) - 1
    if cube is not None:
        obs[24:26] = 2 * (np.asarray(cube) - ws[:2, 0]) / (ws[:2, 1] - ws[:2, 0]) - 1
        obs[26:28] = (0., 1.)
        obs[30] = 1.
    obs[31] = age
    obs[32] = time_left
    return obs


class Sensor36Test(unittest.TestCase):
    def test_before_any_detection(self):
        f = Sensor36Features(PROFILE)
        x = f.update(frame())
        self.assertEqual(x.shape, (SIZE,))
        self.assertEqual(x[31], -1.)
        np.testing.assert_array_equal(x[24:28], 0.)
        np.testing.assert_array_equal(x[32:35], 0.)
        np.testing.assert_allclose(x[28:30], [(.39 - .30) / .1, 0.], atol=1e-6)

    def test_latch_and_displacement(self):
        f = Sensor36Features(PROFILE)
        x = f.update(frame(tcp=(.25, 0., .06), cube=(.30, .02), age=0.))
        np.testing.assert_allclose(x[24:26], [1., .4], atol=1e-5)
        self.assertEqual(x[30], 1.)
        self.assertEqual(x[31], 0.)
        # The same camera result repeated (age grows) must not move the latched TCP.
        x = f.update(frame(tcp=(.26, 0., .06), cube=(.30, .02), age=.13))
        np.testing.assert_allclose(x[32:35], [.2, 0., 0.], atol=1e-5)
        # Occluded: the estimate stays, the displacement and the elapsed time grow.
        x = f.update(frame(tcp=(.28, .01, .04)))
        np.testing.assert_allclose(x[24:26], [.4, .2], atol=1e-5)
        np.testing.assert_allclose(x[32:35], [.6, .2, -.4], atol=1e-5)
        self.assertAlmostEqual(float(x[31]), .08 / 3, places=6)
        self.assertEqual(x[30], 0.)

    def test_new_detection_resets_memory(self):
        f = Sensor36Features(PROFILE)
        f.update(frame(tcp=(.25, 0., .06), cube=(.30, .02), age=0.))
        f.update(frame(tcp=(.27, 0., .06), cube=(.30, .02), age=.13))
        x = f.update(frame(tcp=(.28, 0., .06), cube=(.31, .02), age=0.))
        np.testing.assert_array_equal(x[32:35], 0.)
        np.testing.assert_allclose(x[24], .6, atol=1e-5)
        f.reset()
        self.assertEqual(f.update(frame())[31], -1.)

    def test_rejects_wrong_input(self):
        with self.assertRaises(ValueError):
            Sensor36Features(PROFILE).update(np.zeros(32))

    def test_relabel_gripper_ramp_end(self):
        labels = np.zeros((5, 6), dtype=np.float32)
        labels[:, 5] = [-.9, -.5, 0., .5, .99]
        labels[0, :3] = [.9, 0., 0.]
        fixed = relabel(labels)
        np.testing.assert_allclose(fixed[:, 5], .99)
        self.assertAlmostEqual(float(fixed[0, 0]), .5, places=6)


class WarmStartScheduleTest(unittest.TestCase):
    def test_actor_delay_and_rate(self):
        import gymnasium as gym
        from pick_place_sac.sensor36 import WarmStartSAC

        class Dummy(gym.Env):
            observation_space = gym.spaces.Box(-4, 4, (SIZE,), np.float32)
            action_space = gym.spaces.Box(-1, 1, (6,), np.float32)

        from stable_baselines3.common.logger import configure

        model = WarmStartSAC("MlpPolicy", Dummy(), learning_rate=1e-4, device="cpu")
        model.set_logger(configure(None, []))
        optimizers = [model.actor.optimizer, model.critic.optimizer]
        model._update_learning_rate(optimizers)
        self.assertEqual(model.actor.optimizer.param_groups[0]["lr"], 1e-4)
        model.actor_delay, model.actor_lr = 10, 3e-5
        model._update_learning_rate(optimizers)
        self.assertEqual(model.actor.optimizer.param_groups[0]["lr"], 0.0)
        self.assertEqual(model.critic.optimizer.param_groups[0]["lr"], 1e-4)
        model._n_updates = 10
        model._update_learning_rate(optimizers)
        self.assertEqual(model.actor.optimizer.param_groups[0]["lr"], 3e-5)


class Sensor36EnvTest(unittest.TestCase):
    def test_env_contract(self):
        from pathlib import Path
        from pick_place_sac.sensor36 import make_env

        root = Path(__file__).resolve().parents[1] / "policies/sensor36_final"
        control = root / "policy_control.yaml"
        calibration = root / "calibration.json"
        if not control.exists() or not calibration.exists():
            self.skipTest("Experiment profile is not available")
        env = make_env(control, calibration)
        try:
            obs, _ = env.reset(seed=22001)
            self.assertEqual(obs.shape, (SIZE,))
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(obs[30], 1.)
            for _ in range(3):
                obs, _, _, _, info = env.step(np.zeros(6, dtype=np.float32))
            self.assertEqual(obs.shape, (SIZE,))
            self.assertIn("steady_grasp", info)
            basic = make_env(control, calibration, reward="basic")
            try:
                basic.reset(seed=22001)
                _, _, _, _, basic_info = basic.step(np.zeros(6, dtype=np.float32))
                self.assertEqual(set(basic_info["reward_terms"]),
                                 {"approach", "goal", "time", "interference", "success", "failure", "timeout"})
                self.assertIn("steady_grasp", basic_info)
            finally:
                basic.close()
            lift = make_env(control, calibration, reward="basic_lift")
            try:
                lift.reset(seed=22001)
                _, _, _, _, lift_info = lift.step(np.zeros(6, dtype=np.float32))
                self.assertEqual(set(lift_info["reward_terms"]),
                                 {"approach", "goal", "time", "interference", "success", "failure", "timeout",
                                  "lift", "lift_progress"})
            finally:
                lift.close()
            # The deployment wrapper reproduces the environment's sensor36 actions from the 33D stream.
            from pick_place_sac.observation import PolicyObservation
            from pick_place_sac.sensor36 import Sensor36Policy, deterministic_actions, new_model

            model = new_model(env, seed=3)
            policy = Sensor36Policy(model)
            camera = PolicyObservation(env.controller, env.target_center_xy_m, env.max_physics_time_s,
                                       env.controller.config["observation"])
            obs, _ = env.reset(seed=22002)
            policy.reset()
            for _ in range(8):
                obs33 = camera.build(
                    time_s=float(env.data.time), q=env.controller.joint_positions(),
                    qvel=env.data.qvel[env.controller.qvel_index], command=env.data.ctrl[env.controller.actuators],
                    tcp_xyz=env.robot.eef_position(), approach_axis=env.robot.eef_rotation()[:, 0],
                    detector=env.detector)
                action = policy.predict(obs33)
                np.testing.assert_allclose(action, np.clip(deterministic_actions(model, obs[None])[0], -1, 1),
                                           atol=1e-6)
                obs, *_ = env.step(action)
            # The existing adapter recognizes a sensor36 archive and keeps the obs33 -> action6 contract.
            import tempfile
            from pick_place_sac.policy_adapter import PolicyAdapter

            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "policy.zip"
                model.save(path)
                adapter = PolicyAdapter(path)
                self.assertEqual(adapter.kind, "sensor36")
                self.assertTrue(adapter.describe()["reset_required"])
                adapter.reset()
                policy.reset()
                obs33 = np.zeros(33, dtype=np.float32)
                np.testing.assert_allclose(adapter.predict(obs33), policy.predict(obs33), atol=1e-6)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
