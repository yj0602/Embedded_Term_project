import unittest
from pathlib import Path

import numpy as np
import yaml

from pick_place_sac.real_robot_dry_run import RobotDryRun
from pick_place_sac.real_robot_feedback import aligned_feedback
from pick_place_sac.real_robot_ik import DRIVER_SPEED_LIMITS_RAD_S, preview_target, tcp_kinematics
from pick_place_sac.record_robot_feedback import JOINT_NAMES, JOINT_TOPIC, POSE_TOPIC


SMOKE_DIR = Path(__file__).resolve().parents[1] / "examples" / "smoke_shaped"
BASE_NS = 1_796_122_480_000_000_000
Q = [-0.07976700097005335, -1.6367575006739792, 1.560058461279697,
     0.9771457618831534, -0.0015339807878856412, 0.6120583343663708]
XYZ = [0.18144454656303716, 0.011401829458935551, 0.022960742739614612]
QUATERNION = [-0.013957078030109496, 0.944248139796097,
              0.021366708370849502, 0.3282439858365529]


def joint(stamp, *, position=Q, **fields):
    return {
        "topic": JOINT_TOPIC, "source_stamp_ns": stamp, "received_ros_ns": stamp + 10_000_000,
        "joint_names": list(JOINT_NAMES), "joint_position_rad": position,
        "joint_velocity_rad_s": None, "last_applied_target_rad": None, **fields,
    }


def pose(stamp, **fields):
    return {
        "topic": POSE_TOPIC, "source_stamp_ns": stamp + 2_000_000, "received_ros_ns": stamp + 12_000_000,
        "frame_id": "base_link", "tcp_xyz_m": XYZ, "tcp_quaternion_xyzw": QUATERNION, **fields,
    }


class RealRobotDryRunTests(unittest.TestCase):
    def test_velocity_uses_source_time_and_keeps_missing_previous_target(self):
        stamp = BASE_NS + 50_000_000
        position = [Q[0] + 0.02, *Q[1:]]
        first, second = aligned_feedback([joint(BASE_NS), pose(BASE_NS), pose(stamp), joint(stamp, position=position)])
        self.assertIn("joint_velocity_unavailable", first.issues)
        self.assertEqual(second.issues, ())
        self.assertEqual(second.velocity_source, "position_difference")
        np.testing.assert_allclose(second.velocity, [0.4, 0, 0, 0, 0, 0])
        self.assertIsNone(second.last_target)

    def test_stale_missing_and_gapped_feedback_are_blocked(self):
        stale = joint(BASE_NS, received_ros_ns=BASE_NS + 210_000_000)
        later = BASE_NS + 200_000_000
        frames = list(aligned_feedback([
            stale, joint(BASE_NS), pose(BASE_NS), joint(later), pose(later),
            joint(later + 50_000_000), pose(later + 50_000_000, frame_id="wrong"),
        ]))
        self.assertIn("stale_or_unsynchronized_joint_feedback", frames[0].issues)
        self.assertIn("joint_feedback_gap", frames[2].issues)
        self.assertIn("tcp_feedback_missing_or_unsynchronized", frames[3].issues)

    def test_kinematics_matches_robot_log_and_jacobian(self):
        q = np.array(Q)
        xyz, _, jacobian = tcp_kinematics(q)
        np.testing.assert_allclose(xyz, XYZ, atol=1e-10)
        for joint_index in range(3):
            bumped = q.copy()
            bumped[joint_index] += 1e-6
            finite_diff = (tcp_kinematics(bumped)[0] - xyz) / 1e-6
            np.testing.assert_allclose(finite_diff, jacobian[:, joint_index], atol=1e-6)

    def test_ik_honors_period_speed_and_has_no_target_outside_workspace(self):
        q = np.array([0, -0.7671, 1.5153, 0, 0, 0.2])
        config = yaml.safe_load((SMOKE_DIR / "policy_control.yaml").read_text())
        limits = np.array([config["joint_limits_rad"][name] for name in JOINT_NAMES]).T
        xyz = tcp_kinematics(q)[0]
        period = 0.05
        result = preview_target([0.1, 0, 0, 0.02, -0.02, -0.3], xyz, q, limits, config, period)
        self.assertIsNotNone(result.targets_rad)
        self.assertTrue(np.all(np.abs(result.targets_rad - q) <= DRIVER_SPEED_LIMITS_RAD_S * period + 1e-9))
        self.assertLess(result.targets_rad[3], q[3])
        self.assertGreater(result.targets_rad[4], q[4])
        bad = preview_target([0] * 6, np.zeros(3), q, limits, config, period)
        self.assertEqual(bad.reason, "tcp_outside_workspace")
        self.assertIsNone(bad.targets_rad)

    def test_strict_replay_blocks_and_explicit_hold_yields_dry_run_candidate(self):
        later = BASE_NS + 50_000_000
        _, frame = aligned_feedback([joint(BASE_NS), pose(BASE_NS), joint(later), pose(later)])
        runner = RobotDryRun(SMOKE_DIR, period_s=0.05)
        result = runner.preview(frame)
        self.assertEqual(result["reasons"], ["last_applied_target_unavailable"])
        runner.assume_stationary_hold = True
        result = runner.preview(frame)
        self.assertEqual(result["status"], "candidate")
        self.assertFalse(result["hardware_output"])
        self.assertEqual(result["previous_target_source"], "assumed_stationary_hold")
        self.assertEqual(len(result["observation"]), 33)
        self.assertEqual(len(result["action"]), 6)
        self.assertEqual(set(result["joint_target_rad"]), set(JOINT_NAMES))
        self.assertFalse(result["vision_valid"])


if __name__ == "__main__":
    unittest.main()
