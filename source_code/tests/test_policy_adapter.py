import json
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np
import torch

from pick_place_sac import real_robot_ik as ik
from pick_place_sac.policy_adapter import (
    SIM_FROM_POSE, PolicyAdapter, export_bundle, make_paired_env, observation_replay, policy_approach_axis,
    replay, sim_episode,
)
from pick_place_sac.robust_eval import PerturbedDetector, limit_rates, rate_limited_targets
from pick_place_sac.student_policy import STUDENT_CONTRACT, StudentNetwork


ROOT = Path(__file__).resolve().parents[1]
CONTROL_TEXT = (ROOT / "policy_control_training.yaml").read_text(encoding="utf-8").replace(
    "control_period_s: 0.01", "control_period_s: 0.04")


def course_fk_rotation(joints):
    transform = np.eye(4)
    for index, fixed in enumerate(ik.FIXED_TRANSFORMS):
        transform = transform @ fixed
        if index < 5:
            transform = transform @ ik.transform_xyz_rpy((0, 0, 0), (0, 0, joints[index]))
    return transform[:3, :3]


class PolicyAdapterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        cls.control = tmp / "policy_control.yaml"
        cls.control.write_text(CONTROL_TEXT, encoding="utf-8")
        cls.calibration = tmp / "calibration.json"
        cls.calibration.write_text(json.dumps({"contact_height_band_m": [.0108, .0311]}), encoding="utf-8")
        torch.manual_seed(0)
        network = StudentNetwork(True, "transport12")
        cls.student = tmp / "student.pt"
        torch.save(dict(contract=STUDENT_CONTRACT, history=True, context="transport12",
                        state=network.state_dict()), cls.student)
        cls.env = make_paired_env(cls.control, cls.calibration)

    @classmethod
    def tearDownClass(cls):
        cls.env.close()
        cls.tmp.cleanup()

    def test_policy_approach_axis_is_training_axis_from_course_fk_pose(self):
        env = self.env
        rng = np.random.default_rng(1)
        env.reset(seed=22201)
        for _ in range(12):
            env.step(rng.uniform(-1, 1, 6))
            pose = course_fk_rotation(env.controller.joint_positions())
            np.testing.assert_allclose(pose @ SIM_FROM_POSE, env.robot.eef_rotation(), atol=1e-4)
            wxyz = np.zeros(4)
            mujoco.mju_mat2Quat(wxyz, pose.reshape(-1))
            np.testing.assert_allclose(policy_approach_axis([*wxyz[1:], wxyz[0]]),
                                       env.robot.eef_rotation()[:, 0], atol=1e-4)

    def test_student_reset_repeats_and_input_is_validated(self):
        policy = PolicyAdapter(self.student)
        self.assertEqual(policy.kind, "student")
        self.assertEqual(policy.history_frames, 12)
        rng = np.random.default_rng(2)
        inputs = rng.uniform(-1, 1, (6, 33)).astype(np.float32)
        policy.reset()
        first = [policy.predict(x) for x in inputs]
        policy.reset()
        second = [policy.predict(x) for x in inputs]
        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.all(np.abs(first) <= 1))
        with self.assertRaises(ValueError):
            policy.predict(np.full(33, 1.5, np.float32))
        with self.assertRaises(ValueError):
            policy.predict(np.zeros(32, np.float32))

    def test_recorded_feedback_rebuilds_the_simulated_observation_and_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = export_bundle(self.student, self.control, Path(tmp) / "bundle", self.env)
            policy = PolicyAdapter(bundle / "policy.pt")
            obs, actions, feedback, vision = sim_episode(self.env, policy, 22202, 40, record=True)
            rebuilt, replayed = observation_replay(bundle, feedback, vision)
            np.testing.assert_allclose(rebuilt, obs, atol=1e-6)
            np.testing.assert_allclose(replayed, actions, atol=1e-6)
            rows = replay(bundle, feedback, vision, .04)
            self.assertEqual(len(rows), len(actions))
            self.assertTrue(all(row["hardware_output"] is False for row in rows))
            self.assertTrue(any(row["vision_valid"] for row in rows if "vision_valid" in row))

    def test_perturbed_detector_is_reproducible_and_drops(self):
        env = self.env
        env.reset(seed=22203)
        inner = env.detector
        noisy = PerturbedDetector(inner, xy_sigma_m=.002, yaw_sigma_rad=.05)
        noisy.next_seed = (22203, 1)
        noisy.reset()
        a = noisy.detect()
        noisy.reset()
        b = noisy.detect()
        clean = inner.detect()
        np.testing.assert_array_equal(a.plane_xy_m, b.plane_xy_m)
        self.assertGreater(np.linalg.norm(a.plane_xy_m - clean.plane_xy_m), 0)
        self.assertLess(np.linalg.norm(a.plane_xy_m - clean.plane_xy_m), .02)
        dropped = PerturbedDetector(inner, drop=1.0)
        self.assertIsNone(dropped.detect())
        self.assertEqual(dropped.missed, 1)

    def test_uniform_driver_rate_preserves_direction_with_a_zero_axis(self):
        prior = np.array([.1, -.2, .3, .4, .5, .6])
        delta = np.array([.10, -.04, 0., .02, -.08, -.12])
        step = .04 * ik.DRIVER_SPEED_LIMITS_RAD_S
        expected_ratio = np.min(step[np.nonzero(delta)] / np.abs(delta[np.nonzero(delta)]))
        result = rate_limited_targets(prior, prior + delta, step, uniform=True)
        np.testing.assert_allclose(result - prior, expected_ratio * delta, atol=1e-12)
        np.testing.assert_array_equal(rate_limited_targets(prior, prior, step, uniform=True), prior)
        clipped = rate_limited_targets(prior, prior + delta, step)
        self.assertGreater(np.linalg.norm(clipped - result), .001)

    def test_gripper_and_arm_limits_apply_only_to_selected_axes(self):
        prior = np.zeros(6)
        request = np.array([.1, -.1, .1, -.1, .1, -.1])
        step = .04 * ik.DRIVER_SPEED_LIMITS_RAD_S
        grip = rate_limited_targets(prior, request, np.r_[np.full(5, np.inf), step[5]])
        arm = rate_limited_targets(prior, request, np.r_[step[:5], np.inf])
        np.testing.assert_array_equal(grip[:5], request[:5])
        self.assertEqual(grip[5], -step[5])
        self.assertEqual(arm[5], request[5])
        self.assertTrue(np.all(np.abs(arm[:5]) <= step[:5]))

    def test_driver_rate_limit_bounds_each_target_change(self):
        env = make_paired_env(self.control, self.calibration)
        try:
            limits = np.full(6, .35)
            limit_rates(env, limits)
            env.reset(seed=22204)
            for _ in range(5):
                prior = env.data.ctrl[env.controller.actuators].copy()
                env.step(np.array([1, 1, -1, 1, 1, -1], np.float32))
                change = np.abs(env.data.ctrl[env.controller.actuators] - prior)
                self.assertTrue(np.all(change <= limits * env.control_period_s + 1e-9))
                obs = env.sensor()
                limits_span = env.controller.high - env.controller.low
                measured = env.controller.joint_positions()
                sent = env.data.ctrl[env.controller.actuators]
                measured_norm = np.clip(2 * (measured - env.controller.low) / limits_span - 1, -1, 1)
                np.testing.assert_allclose(obs[:6], measured_norm, atol=1e-7)
                np.testing.assert_allclose(obs[12:18], 2 * (sent - env.controller.low) / limits_span - 1, atol=1e-7)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
