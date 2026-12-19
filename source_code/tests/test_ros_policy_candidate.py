import json
from contextlib import closing, redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mujoco
import numpy as np

from pick_place_sac.action_mapping import action_steps, rate_limited_targets
from pick_place_sac.real_robot_ik import DRIVER_SPEED_LIMITS_RAD_S, policy_interpolation, preview_target, tcp_kinematics
from pick_place_sac.record_robot_feedback import APPLIED_TARGET_TOPIC, JOINT_NAMES, JOINT_TOPIC
from pick_place_sac.ros_policy_candidate import CANDIDATE_TOPIC, CUBE_TOPIC, CandidateLoop, PERIOD_NS, live, replay
from pick_place_sac.sensor36 import make_env


BUNDLE = Path("policies/sensor36_final")
BASE = 1_800_000_000_000_000_000
Q = np.array([0., -.7671, 1.5153, 0., 0., .2])
TEST_ACTION = [.2, 0., 0., .5, .3, 1.]


def joint(stamp, *, q=Q, velocity=None, **extra):
    return dict(topic=JOINT_TOPIC, source_stamp_ns=stamp, received_ros_ns=stamp + 10_000_000,
                joint_names=JOINT_NAMES, joint_position_rad=q, joint_velocity_rad_s=velocity, **extra)


def target(stamp, q=Q):
    return dict(topic=APPLIED_TARGET_TOPIC, source_stamp_ns=stamp, received_ros_ns=stamp + 5_000_000,
                joint_names=JOINT_NAMES, joint_position_rad=q)


def cube(stamp):
    return dict(stamp_s=stamp / 1e9, frame_id="base_link", center_xyz_m=[.30, 0., .015],
                yaw_rad=.12, valid=True, confidence=.9)


class ActionParityTest(unittest.TestCase):
    def test_policy_interpolation_preserves_ik_tcp_direction_within_joint_caps(self):
        # A Seed-independent example from an applied-goal pair in the operator's log.
        prior = np.array([-.021476, -.834486, 1.549321, .036816, .050621, .113515])
        goal = np.array([-.021302, -.870579, 1.551870, .059740, .080092, .096436])
        step = DRIVER_SPEED_LIMITS_RAD_S * .04
        independent = rate_limited_targets(prior, goal, step)
        coordinated = policy_interpolation(prior, goal, step)
        origin = tcp_kinematics(prior)[0]
        direction = tcp_kinematics(goal)[0] - origin
        self.assertLess((tcp_kinematics(independent)[0] - origin) @ direction, 0.)
        self.assertGreater((tcp_kinematics(coordinated)[0] - origin) @ direction, 0.)
        self.assertTrue(np.all(np.abs(coordinated - prior) <= step + 1e-10))
        self.assertEqual(coordinated[-1], independent[-1])

    def test_stream_x_with_a_lagging_wrist_keeps_the_requested_tcp_direction(self):
        loop = CandidateLoop(BUNDLE)
        q = np.array([.114614115, -.856017867, 1.385250915, .322589516, -.012695751, .2])
        applied = q.copy()
        applied[3] += .03
        xyz = tcp_kinematics(q)[0]
        candidate = preview_target([.5, 0, 0, 0, 0, -.414876], xyz, applied, loop.runner.limits,
                                   loop.runner.config, .04, measured_joints=q)
        self.assertIsNotNone(candidate.targets_rad, candidate.reason)
        self.assertAlmostEqual(candidate.requested_tcp_xyz_m[0] - xyz[0], .0064)
        self.assertEqual(candidate.motion_scale, .5)
        self.assertGreater(candidate.solved_tcp_xyz_m[0], xyz[0])

    def test_period_scaling_is_idempotent_and_legacy_increments_stay_absolute(self):
        with closing(make_env(BUNDLE / "policy_control.yaml", BUNDLE / "calibration.json", reward="basic")) as env:
            ctl = env.controller
            self.assertEqual(ctl.config["timing"]["rate_reference_period_s"], .025)
            for _ in range(2):
                ctl.scale_for_period(.04)
                np.testing.assert_allclose(ctl.xyz_scale, [.0128, .0128, .008])
                np.testing.assert_allclose(ctl.max_step, [.192] * 3 + [.16, .128, .128])
            legacy = {**ctl.config, "timing": {}}
            for period in (.025, .04):
                xyz, steps = action_steps(legacy, period)
                np.testing.assert_allclose(xyz, [.008, .008, .005])
                np.testing.assert_allclose(steps, [.12] * 3 + [.10, .08, .08])
            self.assertEqual(ctl.config["xyz_step_m"], [.008, .008, .005])

    def test_sim_and_preview_match_on_yaw_flex_grip_backtracking_and_speed_limits(self):
        with closing(make_env(BUNDLE / "policy_control.yaml", BUNDLE / "calibration.json", reward="basic")) as env:
            env.reset(seed=65012)
            ctl = env.controller
            prior = env.data.ctrl[ctl.actuators].copy()
            xyz = env.robot.eef_position()
            obs = env.sensor()
            for action in ([0, 0, 0, .01, -.01, -.2], TEST_ACTION, [1, 1, -1, 1, 1, -1]):
                with self.subTest(action=action):
                    env.data.ctrl[ctl.actuators] = prior
                    np.testing.assert_array_equal(env.sensor(), obs)
                    simulated = ctl.apply(action)
                    real = preview_target(action, xyz, prior, (ctl.low, ctl.high), ctl.config, .04)
                    self.assertTrue(simulated.accepted)
                    self.assertIsNotNone(real.targets_rad)
                    np.testing.assert_array_equal(real.requested_tcp_xyz_m, simulated.requested_xyz_m)
                    self.assertEqual(real.motion_scale, simulated.motion_scale)
                    np.testing.assert_array_equal(real.targets_rad[3:], simulated.targets_rad[3:])
                    np.testing.assert_allclose(real.targets_rad[:3], simulated.targets_rad[:3], rtol=0., atol=1e-5)
                    self.assertTrue(np.all(np.abs(real.targets_rad - prior) <= DRIVER_SPEED_LIMITS_RAD_S * .04 + 1e-12))
            self.assertEqual(real.motion_scale, .25)
            prior[:3], _, _ = env.robot.solve_position_ik([.225, 0., .009], (0., 0.), arm_seed=prior[:3])
            env.data.qpos[ctl.qpos_index] = env.data.ctrl[ctl.actuators] = prior
            mujoco.mj_forward(env.model, env.data)
            xyz = env.robot.eef_position()
            action = [0., 0., -1., 0., 0., 0.]
            simulated = ctl.apply(action)
            real = preview_target(action, xyz, prior, (ctl.low, ctl.high), ctl.config, .04)
            self.assertLess(real.requested_tcp_xyz_m[2], ctl.workspace[2, 0])
            self.assertEqual(simulated.solved_xyz_m[2], ctl.workspace[2, 0])
            self.assertEqual(real.reason, "limited")
            np.testing.assert_allclose(real.targets_rad, simulated.targets_rad, rtol=0., atol=1e-5)


class CandidateLoopTest(unittest.TestCase):
    def setUp(self):
        self.loop = CandidateLoop(BUNDLE)

    def feed(self):
        self.loop.ingest_feedback(target(BASE))
        self.loop.ingest_feedback(joint(BASE))
        self.loop.ingest_feedback(joint(BASE + PERIOD_NS))
        self.loop.ingest_cube(cube(BASE + PERIOD_NS), BASE + PERIOD_NS + 8_000_000)

    def tick(self, offset=50_000_000):
        row = self.loop.tick(BASE + offset, offset, mode="offline_candidate")
        json.dumps(row, allow_nan=False)
        return row

    def test_recorded_policy_and_action_follow_full_candidate_path(self):
        self.feed()
        result = self.tick()
        self.assertTrue(result["policy_called"])
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(len(result["observation"]), 33)
        self.assertEqual(len(result["action"]), 6)
        self.assertEqual(tuple(result["joint_target_rad"]), JOINT_NAMES)
        self.assertFalse(result["hardware_output"])
        self.assertTrue(result["vision_valid"])
        self.assertTrue(self.loop.runner.policy._policy.features.seen)
        self.assertEqual(result["tcp_source"], "joint_sample_fk")
        self.assertEqual(result["velocity_source"], "position_difference")
        self.assertEqual(result["joint_transit_ms"], 10.)
        self.assertEqual(result["cube_transit_ms"], 8.)
        self.assertGreater(result["inference_ms"], 0.)
        self.assertGreater(result["ik_ms"], 0.)
        with patch.object(self.loop.runner.policy._policy, "predict", return_value=TEST_ACTION):
            next_result = self.tick(90_000_000)
        expected = preview_target(TEST_ACTION, tcp_kinematics(Q)[0], Q, self.loop.runner.limits,
                                  self.loop.runner.config, .04)
        np.testing.assert_allclose(list(next_result["joint_target_rad"].values()), expected.targets_rad)
        self.assertEqual(next_result["control_interval_ms"], 40.)

    def test_missing_and_stale_joint_and_applied_target_block_candidates(self):
        self.assertEqual(self.tick(0)["reasons"], ["joint_feedback_missing"])
        self.loop.ingest_feedback(joint(BASE + PERIOD_NS, velocity=np.zeros(6)))
        missing_target = self.tick()
        self.assertEqual(missing_target["reasons"], ["last_applied_target_unavailable"])
        self.assertFalse(missing_target["policy_called"])
        self.loop.ingest_feedback(target(BASE))
        self.loop.ingest_feedback(joint(BASE - PERIOD_NS, q=Q + .1))
        self.assertEqual(self.tick(90_000_000)["joint_position_rad"], Q.tolist())
        self.assertIn("joint_feedback_stale", self.tick(250_000_000)["reasons"])
        self.loop.ingest_feedback(joint(BASE + 280_000_000, velocity=np.zeros(6)))
        stale_target = self.tick(290_000_000)
        self.assertEqual(stale_target["reasons"], ["applied_target_stale"])
        self.assertNotIn("joint_target_rad", stale_target)

    def test_stream_policy_reuses_real_velocity_across_40ms_ticks_with_clock_offset(self):
        loop = CandidateLoop(BUNDLE, receipt_age=True)
        skew = 100_000_000
        for elapsed, roll in ((0, 0.), (50_000_000, .002)):
            position = Q.copy()
            position[4] = roll
            loop.ingest_feedback({
                **joint(BASE + skew + elapsed, q=position), "received_ros_ns": BASE + elapsed,
            })
        loop._set_target(BASE + skew + 60_000_000, BASE + 60_000_000, Q)
        loop.ingest_cube(cube(BASE + 58_000_000), BASE + 60_000_000)
        first = loop.tick(BASE + 60_000_000, 60_000_000, mode="policy_stream", action_only=True)
        second = loop.tick(BASE + 100_000_000, 100_000_000, mode="policy_stream", action_only=True)
        for row in (first, second):
            self.assertEqual(row["status"], "action")
            self.assertTrue(row["vision_valid"])
            self.assertNotIn("joint_target_rad", row)
            self.assertEqual(len(row["action"]), 6)
            self.assertAlmostEqual(row["joint_velocity_rad_s"][4], .04)
        self.assertEqual(first["stamp_ns"], second["stamp_ns"])
        stale = loop.tick(BASE + 260_000_000, 260_000_000, mode="policy_stream", action_only=True)
        self.assertIn("joint_feedback_stale", stale["reasons"])

    def test_invalid_actions_and_ik_failure_return_no_joint_candidate(self):
        self.feed()
        for index, action in enumerate(([0.] * 5, [float("nan")] * 6, [1.01] * 6)):
            with patch.object(self.loop.runner.policy._policy, "predict", return_value=action):
                invalid = self.tick(50_000_000 + index * PERIOD_NS)
                self.assertEqual(invalid["reasons"], ["invalid_policy_action"])
                self.assertNotIn("joint_target_rad", invalid)
        self.loop.ingest_feedback(joint(BASE + 160_000_000, velocity=np.zeros(6)))
        self.loop.runner.config["ik"]["accepted_residual_m"] = 1e-14
        with patch.object(self.loop.runner.policy._policy, "predict", return_value=TEST_ACTION):
            rejected = self.tick(170_000_000)
        self.assertEqual(rejected["reasons"], ["ik_rejected"])
        self.assertIsNone(rejected["joint_target_rad"])
        self.assertGreater(rejected["ik_residual_m"], 1e-14)

    def test_replay_uses_arrival_order_and_masks_stale_vision(self):
        feedback = [target(BASE)]
        for i in range(12):
            feedback.append(joint(BASE + i * PERIOD_NS, velocity=np.zeros(6)))
        feedback.append(target(BASE + 6 * PERIOD_NS))
        old = BASE - 60_000_000_000
        vision = [{**cube(old), "received_ros_ns": old},
                  {**cube(BASE + PERIOD_NS), "received_ros_ns": BASE + PERIOD_NS + 6_000_000}]
        rows = list(replay(self.loop, reversed(feedback), vision))
        self.assertTrue(all(row["control_interval_ms"] == 40. for row in rows[1:]))
        self.assertEqual(rows[1]["cube_feedback"], "stale")
        self.assertFalse(rows[1].get("vision_valid", False))
        self.assertTrue(any(row.get("vision_valid") for row in rows))
        stale = [row for row in rows if row["cube_feedback"] == "stale"]
        self.assertTrue(stale)
        self.assertTrue(all(not row.get("vision_valid", False) for row in stale))
        self.assertTrue(all(row["hardware_output"] is False for row in rows))

    def test_ros_bindings_subscribe_to_feedback_and_publish_only_diagnostic_strings(self):
        class JointState:
            def __init__(self, stamp):
                sec, nanosec = divmod(stamp, 10**9)
                self.header = SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec))
                self.name, self.position, self.velocity, self.effort = JOINT_NAMES, Q, np.zeros(6), []

        class String:
            def __init__(self, data):
                self.data = data

        subscribers = {}
        node = Mock()
        node.resolve_topic_name.side_effect = lambda name: name
        node.get_clock.return_value.now.return_value.nanoseconds = BASE + PERIOD_NS
        node.create_subscription.side_effect = lambda typ, topic, cb, qos: subscribers.update({topic: (typ, cb)})
        ros = Mock()
        ros.create_node.return_value = node

        def deliver(*_args, **_kwargs):
            subscribers[APPLIED_TARGET_TOPIC][1](JointState(BASE))
            subscribers[JOINT_TOPIC][1](JointState(BASE + 1_000_000))
            subscribers[CUBE_TOPIC][1](String(json.dumps(cube(BASE + 2_000_000))))
            node.create_timer.call_args.args[1]()

        ros.spin_once.side_effect = deliver
        fake_modules = {
            "rclpy": ros,
            "rclpy.clock": SimpleNamespace(Clock=Mock(), ClockType=SimpleNamespace(STEADY_TIME="steady")),
            "rclpy.executors": SimpleNamespace(ExternalShutdownException=type("Shutdown", (Exception,), {})),
            "rclpy.qos": SimpleNamespace(QoSProfile=Mock(), ReliabilityPolicy=SimpleNamespace(
                BEST_EFFORT="best_effort", RELIABLE="reliable")),
            "sensor_msgs.msg": SimpleNamespace(JointState=JointState),
            "std_msgs.msg": SimpleNamespace(String=String),
        }
        with patch.dict(sys.modules, fake_modules), patch("pick_place_sac.ros_policy_candidate.print_record"):
            ros.ok.side_effect = [True, False, True]
            live(self.loop, duration=1., publish_candidates=True)
            node.create_publisher.assert_called_once_with(String, CANDIDATE_TOPIC, 1)
            self.assertEqual(node.create_timer.call_args.args[0], .04)
            self.assertEqual({topic: typ for topic, (typ, _) in subscribers.items()}, {
                JOINT_TOPIC: JointState, APPLIED_TARGET_TOPIC: JointState, CUBE_TOPIC: String,
            })
            sent = node.create_publisher.return_value.publish.call_args.args[0]
            self.assertFalse(json.loads(sent.data)["hardware_output"])
            node.create_publisher.reset_mock()
            ros.ok.side_effect = [True, False, True]
            live(CandidateLoop(BUNDLE), duration=1., publish_candidates=False)
            node.create_publisher.assert_not_called()

    def test_stream_cli_runs_direct_and_sac_dry_run(self):
        module = "pick_place_sac.ros_policy_candidate"
        for use_bundle, prepare, outside in ((False, False, False), (True, False, False),
                                             (True, True, False), (True, True, True), (True, False, True)):
            with self.subTest(bundle=use_bundle, prepare=prepare, outside=outside), TemporaryDirectory() as directory:
                actions_path = Path(directory) / "actions.json"
                actions_path.write_text(json.dumps([[0., 0., 0., .1, .05, 0.],
                                                    [0., 0., 0., 0., .1, 0.],
                                                    [.1, 0., 0., 0., 0., 0.]]), encoding="utf-8")
                measured = Q.copy()
                if outside:
                    measured[0] = .85  # TCP X ≈ 162 mm, with clear approach to the ready pose.
                applied = measured.copy()
                applied[3:5] = [.023, .030]
                arguments = (["--bundle", "policies/sensor36_v11g_sac"]
                             if use_bundle else ["--actions", str(actions_path)])
                if prepare:
                    arguments.append("--prepare")
                subscribers = {}
                node = Mock()
                node.create_subscription.side_effect = lambda _, topic, cb, _qos: subscribers.update({topic: cb})
                node.get_clock.return_value.now.side_effect = lambda: SimpleNamespace(nanoseconds=time.time_ns())
                ros = Mock()
                ros.create_node.return_value = node

                def deliver(_node, timeout_sec):
                    now = time.time_ns()
                    sec, nanosec = divmod(now, 10**9)
                    message = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec)),
                                              name=JOINT_NAMES, position=measured, velocity=np.zeros(6), effort=[])
                    subscribers[JOINT_TOPIC](message)
                    subscribers[APPLIED_TARGET_TOPIC](SimpleNamespace(**{**vars(message), "position": applied}))
                    if use_bundle:
                        subscribers[CUBE_TOPIC](SimpleNamespace(data=json.dumps(cube(now))))
                    time.sleep(timeout_sec)

                ros.spin_once.side_effect = deliver
                fake_modules = {
                    "rclpy": ros,
                    "rclpy.qos": SimpleNamespace(QoSProfile=Mock(), ReliabilityPolicy=SimpleNamespace(BEST_EFFORT=1)),
                    "rclpy.signals": SimpleNamespace(SignalHandlerOptions=SimpleNamespace(NO=0)),
                    "sensor_msgs.msg": SimpleNamespace(JointState=object),
                    "std_msgs.msg": SimpleNamespace(Header=object, String=object),
                    "std_srvs.srv": SimpleNamespace(SetBool=object),
                }
                output = StringIO()
                with patch.dict(sys.modules, fake_modules), redirect_stdout(output):
                    sys.modules.pop(module, None)
                    with patch.object(sys, "argv", [module, "stream", "--duration", ".2", *arguments]):
                        with self.assertRaises(SystemExit) as exit_status:
                            runpy.run_module(module, run_name="__main__")
                rows = [json.loads(line) for line in output.getvalue().splitlines()]
                self.assertEqual(exit_status.exception.code, 2 if outside and not prepare else 0)
                self.assertEqual(rows[-1]["commands_sent"], 0)
                self.assertTrue(all(row["hardware_output"] is False for row in rows[:-1]))
                if outside and prepare:
                    self.assertEqual(rows[0]["phase"], "prepare_preview")
                    self.assertLess(rows[0]["start_tcp_xyz_m"][0], .180)
                    self.assertGreater(rows[0]["goal_tcp_xyz_m"][0], .180)
                    self.assertFalse(rows[-1]["policy_started"])
                elif outside:
                    self.assertEqual(rows[-1]["reason"], "tcp_outside_workspace")
                elif prepare:
                    self.assertEqual(rows[0]["phase"], "prepare_preview")
                    self.assertEqual(rows[1]["phase"], "policy")
                    self.assertTrue(rows[-1]["policy_started"])
                if not outside:
                    self.assertGreater(rows[-1]["steps"], 0)
                if not use_bundle:
                    np.testing.assert_allclose(rows[0]["applied_rad"][3:5], [.023, .030])
                    np.testing.assert_allclose(rows[0]["goal_rad"][3:5], [.031, .0428])
                    np.testing.assert_allclose(rows[1]["goal_tcp_xyz_m"], rows[1]["tcp_xyz_m"], atol=1e-5)
                    self.assertAlmostEqual(rows[1]["goal_rad"][3], .039)
                    self.assertEqual(rows[2]["action"][:3], [.1, 0., 0.])
                    self.assertGreater(rows[2]["goal_tcp_xyz_m"][0], rows[2]["tcp_xyz_m"][0])
                elif not outside:
                    row = next(row for row in rows if row.get("phase") == "policy")
                    np.testing.assert_allclose(row["policy_cube_xy_m"], [.30, 0.], atol=1e-7)
                    self.assertAlmostEqual(row["policy_cube_yaw_rad"], .12)
                    np.testing.assert_allclose(row["policy_cube_yaw_sin_cos"], [np.sin(.48), np.cos(.48)])
                node.create_publisher.assert_not_called()
                node.create_client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
