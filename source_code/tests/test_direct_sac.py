import tempfile
import unittest
from pathlib import Path

import numpy as np

from pick_place_sac.direct_sac import (
    CONTRACT, FRAME_SIZE, OBS_SIZE, READY, REMOVED_TERMS, CurriculumEnv, DirectPolicy, FastTopMaskDetector,
    FeatureProfile, PhaseShaper, SensorFeatures, capture, horizon, restore,
)
from pick_place_sac.observation import TopMaskDetector
from pick_place_sac.student_pilot import PairedEnv


ROOT = Path(__file__).resolve().parents[1]
CONTROL_TEXT = (ROOT / "policy_control_training.yaml").read_text(encoding="utf-8").replace(
    "control_period_s: 0.01", "control_period_s: 0.04")


def make_env(tmp):
    control = Path(tmp) / "policy_control.yaml"
    control.write_text(CONTROL_TEXT, encoding="utf-8")
    env = PairedEnv(policy_config_path=control, calibration={"contact_height_band_m": [.0108, .0311],
                                                            "transport_shaping": True})
    env.detector = FastTopMaskDetector(env, env.controller.config["observation"])
    return env


class DirectSacTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.env = make_env(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()
        cls.tmp.cleanup()

    def test_fast_detector_matches_reference_mask(self):
        env = self.env
        reference = TopMaskDetector(env, env.controller.config["observation"])
        rng = np.random.default_rng(3)
        compared = detected = 0
        for seed in (22011, 22012):
            env.reset(seed=seed)
            for step in range(24):
                action = rng.uniform(-1, 1, 6).astype(np.float32)
                action[2] = -abs(action[2])
                env.step(action)
                if step % 3:
                    continue
                fast, slow = env.detector.detect(), reference.detect()
                compared += 1
                self.assertEqual(fast is None, slow is None)
                if fast is not None:
                    detected += 1
                    np.testing.assert_array_equal(fast.plane_xy_m, slow.plane_xy_m)
                    self.assertEqual(fast.yaw_rad, slow.yaw_rad)
        self.assertGreater(detected, 3)
        self.assertEqual(compared, 16)

    def test_features_are_causal_and_latch_occluded_cube(self):
        env = self.env
        features = SensorFeatures(FeatureProfile.from_env(env))
        env.reset(seed=22013)
        obs = env.sensor()
        self.assertGreater(obs[30], .5)
        first = features.update(obs, np.zeros(6, np.float32))
        self.assertEqual(first.shape, (OBS_SIZE,))
        hidden = obs.copy()
        hidden[24:28] = 0
        hidden[30] = 0
        second = features.update(hidden, np.full(6, .3, np.float32))
        # The latched estimate keeps the cube-relative vector of the last detection.
        np.testing.assert_allclose(second[39:41], first[39:41], atol=1e-6)
        self.assertEqual(second[FRAME_SIZE - 3], 1.0)
        # Older frames in the stack are unchanged by a new input.
        np.testing.assert_array_equal(second[FRAME_SIZE:2 * FRAME_SIZE], first[:FRAME_SIZE])

    def test_snapshot_restore_reproduces_next_step(self):
        env = self.env
        cenv = CurriculumEnv(env, {})
        obs, _ = cenv.reset(options=dict(kind="official", seed=22014))
        rng = np.random.default_rng(5)
        for _ in range(6):
            obs, *_ = cenv.step(rng.uniform(-1, 1, 6))
        snap = capture(env, cenv.features, cenv.shaper, cenv.previous, obs, kind="test")
        action = rng.uniform(-1, 1, 6)
        after, reward, *_ = cenv.step(action)
        for _ in range(4):
            cenv.step(rng.uniform(-1, 1, 6))
        previous, restored = restore(env, cenv.features, cenv.shaper, snap)
        np.testing.assert_array_equal(restored, obs)
        cenv.previous = previous
        again, reward_again, *_ = cenv.step(action)
        np.testing.assert_allclose(again, after, atol=1e-5)
        self.assertAlmostEqual(reward, reward_again, places=5)

    def test_ready_gate_and_reward_use_the_same_conditions(self):
        g = dict(lateral=.003, height=.030, tilt=.10, yaw=.05, grip=.25, cube_xy=np.zeros(2))
        self.assertEqual(PhaseShaper.violations(g), [])
        for key, value, name in (("lateral", .006, "lateral"), ("tilt", .25, "tilt"), ("yaw", .2, "yaw"),
                                 ("grip", .14, "open"), ("height", .050, "height"), ("height", .010, "height")):
            self.assertEqual(PhaseShaper.violations(dict(g, **{key: value})), [name])
        # The potential prefers the grasp point over the cube centre (12 mm away) at equal height.
        self.assertGreater(PhaseShaper.potential(dict(g, lateral=.0, height=.014)),
                           PhaseShaper.potential(dict(g, lateral=.012, height=.014)))
        self.assertEqual(READY["lateral_m"], .005)

    def test_shaped_reward_removes_centre_terms_and_rewards_readiness(self):
        env = self.env
        cenv = CurriculumEnv(env, {})
        cenv.reset(options=dict(kind="official", seed=22016))
        _, reward, _, _, info = cenv.step(np.zeros(6, np.float32))
        terms = info["reward_terms"]
        expected = info["env_reward"] - sum(terms.get(k, 0.) for k in REMOVED_TERMS) + sum(info["shaping"].values())
        self.assertAlmostEqual(reward, expected, places=6)
        self.assertIn("pregrasp_potential", info["shaping"])
        self.assertFalse(info["direct"]["ready"])

    def test_horizon_grows_with_stage_and_full_task_uses_official_limit(self):
        self.assertEqual(horizon("official", 0), 125)
        self.assertGreater(horizon("pregrasp", 3), horizon("pregrasp", 1))
        self.assertEqual(horizon("official", 4), 750)

    def test_saved_policy_matches_training_path(self):
        from stable_baselines3 import SAC

        env = self.env
        cenv = CurriculumEnv(env, {})
        model = SAC("MlpPolicy", cenv, learning_starts=10, buffer_size=200, batch_size=8,
                    policy_kwargs=dict(net_arch=[16]), seed=1, device="cpu")
        model.direct_contract = CONTRACT
        model.direct_profile = FeatureProfile.from_env(env).__dict__
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.zip"
            model.save(path)
            policy = DirectPolicy.load(path)
        obs, _ = cenv.reset(options=dict(kind="official", seed=22015))
        policy.reset()
        sensor_actions = []
        for _ in range(5):
            expected, _ = model.predict(obs, deterministic=True)
            got = policy.predict(env.sensor())
            np.testing.assert_allclose(got, np.clip(expected, -1, 1), atol=1e-6)
            sensor_actions.append(got)
            obs, *_ = cenv.step(expected)


if __name__ == "__main__":
    unittest.main()
