"""Offline checks with the unchanged Week9 controller and a simulated servo bus."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from pick_place_sac.arm_io_feedback import (
    ArmWatchdogMixin, AppliedTargetBus, COMM_TIMEOUT_S, DEFAULT_CONTROL, POLICY_TARGET_FRAME, READY_TARGET_FRAME,
    READY_WAYPOINT_RAD, WorktableClearance,
)
from pick_place_sac.real_robot_ik import tcp_pose
from pick_place_sac.record_robot_feedback import APPLIED_TARGET_TOPIC, JOINT_NAMES, JOINT_TOPIC
from pick_place_sac.robot_action_diagnostic import (
    Feedback, READY_RAD, READY_TOL_RAD, ready_path, ready_path_checker, run_ready, run_targets,
)
from pick_place_sac.ros_policy_candidate import run_stream


OUTSIDE_START = [.69158, -1.19646, 1.481, .60621, 0., .2]  # TCP X ≈ 162.67 mm
WAYPOINT_START = [.63141, -.46762, .91825, 1.06611, .10765, -.04332]


class SimClock:
    seconds = 100.

    def monotonic(self):
        return self.seconds

    def now(self):
        return SimpleNamespace(to_msg=lambda: None)


class RosNode:
    create_publisher = Mock()
    create_subscription = Mock()
    create_service = Mock()
    create_timer = Mock()
    destroy_timer = Mock()
    get_logger = Mock()

    def __init__(self, _name):
        self.clock = SimClock()

    def get_clock(self):
        return self.clock


class ServoBus(AppliedTargetBus):
    """Quantize commands using the course conversion and simulate encoder motion."""

    def __init__(self, codec, start):
        super().__init__(codec, JOINT_NAMES)
        self.q = np.asarray(self._sent_positions(start))
        self.enabled = self.frozen = False
        self.applied = None
        self.writes = []
        self.report = lambda target: setattr(self, "applied", target)
        codec.write_positions = self.write
        codec.disable_torque = lambda: setattr(self, "enabled", False)
        codec.enable_torque_at_current_pose = self.enable
        codec.read_positions = lambda: self.q.tolist()

    def enable(self, _speed, _accel):
        self.enabled = True
        return self.q.tolist()

    def write(self, raw, speed, acceleration):
        assert self.enabled
        self.writes.append((np.asarray(raw), speed, acceleration))
        sent = np.asarray(self._sent_positions(raw))
        if not self.frozen:
            moving = np.abs(sent - self.q) > 5 * (2 * np.pi / self.bus.config.ticks_per_rev)
            self.q = np.where(moving, sent, self.q)

    def verify_torque_off(self):
        assert not self.enabled

    def verify_hold(self, _positions):
        assert self.enabled


class LocalWeek9:
    def __init__(self, testcase, start=None):
        root = Path(__file__).resolve().parents[2] / "reference_labs/week09/source_code"
        code, config_path = root, root / "joints.yaml"
        if not root.is_dir():
            package = Path.home() / "week9/week09_mujoco_ros"
            code, config_path = package / "week09_mujoco_ros", package / "config/joints.yaml"
            if not code.is_dir():
                testcase.skipTest("Week9 reference checkout unavailable")
        hardware = runpy.run_path(str(code / "hardware_interface.py"))
        config = hardware["load_joint_config"](str(config_path))
        codec = hardware["FeetechBus"].__new__(hardware["FeetechBus"])
        codec.config = config
        self.bus = ServoBus(codec, READY_RAD + [.02, .05, -.05, .02, 0., 0.] if start is None else start)
        self.clock = SimClock()
        self.control = yaml.safe_load(DEFAULT_CONTROL.read_text(encoding="utf-8"))
        messages = SimpleNamespace(JointState=Mock)
        services = SimpleNamespace(SetBool=SimpleNamespace(Request=Mock, Response=Mock))
        modules = {
            "week09_fixture.hardware_interface": SimpleNamespace(
                FeetechBus=type(codec), JointConfig=type(config), load_joint_config=hardware["load_joint_config"]),
            "ament_index_python.packages": SimpleNamespace(get_package_share_directory=Mock()),
            "rclpy": Mock(), "rclpy.node": SimpleNamespace(Node=RosNode),
            "rclpy.clock": SimpleNamespace(Clock=Mock(), ClockType=SimpleNamespace(STEADY_TIME=1)),
            "rclpy.executors": SimpleNamespace(ExternalShutdownException=RuntimeError),
            "sensor_msgs.msg": messages, "std_srvs.srv": services,
        }
        for context in (patch.dict(sys.modules, modules), patch("pick_place_sac.arm_io_feedback.time", self.clock)):
            context.start()
            testcase.addCleanup(context.stop)
        course = runpy.run_path(str(code / "arm_io.py"), run_name="week09_fixture.arm_io")["ArmIoNode"]
        course._control_step.__globals__["time"] = self.clock

        class Driver(ArmWatchdogMixin, course):
            pass

        table = WorktableClearance(-100.)
        self.driver = Driver(self.bus, config, workspace=self.control["tcp_workspace_m"], worktable=table)
        self.driver._read_and_publish()
        self.next_read = self.clock.seconds + 1. / config.publish_hz
        self.next_write = self.clock.seconds + 1. / config.control_hz
        self.read_period, self.write_period = 1. / config.publish_hz, 1. / config.control_hz
        self.commands, self.torque_requests = [], []
        self.missing_reads = False

    def only_arm_driver(self):
        return True

    def set_torque(self, enabled):
        self.torque_requests.append(enabled)
        result = self.driver._on_set_torque(SimpleNamespace(data=enabled), SimpleNamespace())
        if not result.success:
            raise RuntimeError(result.message)
        return result.message

    def hold(self):
        result = self.driver._on_hold(None, SimpleNamespace())
        return result.success, result.message

    def send_target(self, position, *, preparing=False, policy=False):
        self.commands.append(np.asarray(position))
        frame = READY_TARGET_FRAME if preparing else POLICY_TARGET_FRAME if policy else ""
        header = SimpleNamespace(frame_id=frame)
        self.driver._on_target(SimpleNamespace(header=header, name=JOINT_NAMES, position=position))

    def spin(self, timeout=.02):
        end = self.clock.seconds + timeout
        while min(self.next_read, self.next_write) <= end:
            self.clock.seconds = min(self.next_read, self.next_write)
            if self.clock.seconds == self.next_read:
                if not self.missing_reads:
                    self.driver._read_and_publish()
                self.next_read += self.read_period
            if self.clock.seconds == self.next_write:
                self.driver._control_step()
                self.next_write += 1. / self.driver._config.control_hz
        self.clock.seconds = end

    def read(self, topic):
        value = self.driver._measured if topic == JOINT_TOPIC else self.bus.applied
        arrived = self.bus.last_read_s
        if value is None or self.clock.seconds - arrived >= COMM_TIMEOUT_S:
            return None
        stamp = round(arrived * 1e9)
        return Feedback(stamp, arrived, value, stamp)


class Week9ControlTests(unittest.TestCase):
    def test_ready_uses_absolute_target_and_week9_interpolation(self):
        io = LocalWeek9(self)
        first = io.bus.q.copy()
        summary = run_ready(io, ready_path_checker(io.control), execute=True, clock=io.clock.monotonic)
        self.assertEqual(summary["status"], "settled", summary)
        self.assertLessEqual(summary["max_ready_error_rad"], READY_TOL_RAD)
        self.assertTrue(summary["hold_confirmed"])
        self.assertTrue(io.bus.enabled)
        self.assertEqual(io.torque_requests, [True])
        self.assertGreater(len(io.commands), 1)
        np.testing.assert_allclose(io.commands, np.broadcast_to(READY_RAD, (len(io.commands), 6)))
        raw = [first, *(q for q, _, _ in io.bus.writes)]
        limits = np.asarray(list(io.driver._config.max_vel_rad_s.values())) * io.write_period
        self.assertTrue(np.all(np.abs(np.diff(raw, axis=0)) <= limits + 1e-10))
        self.assertEqual({pair[1:] for pair in io.bus.writes}, {(3000, 30)})

    def test_action_stream_keeps_sending_with_lagging_encoders(self):
        io = LocalWeek9(self)
        io.bus.frozen = True  # Target writes continue even if measured positions never follow.
        action = [0., 0., 0., .4, 0., -.4]
        rows = []
        result = run_stream(io, io.control, lambda *_: action, execute=True, duration=1.,
                            emit=rows.append, clock=io.clock.monotonic)
        self.assertEqual(result["reason"], "completed", result)
        self.assertGreater(result["commands_sent"], 20)
        self.assertTrue(result["hold_confirmed"])
        self.assertGreater(abs(rows[0]["goal_rad"][4] - rows[0]["measured_rad"][4]), .04)
        self.assertEqual(len({tuple(row["measured_rad"]) for row in rows[:-1]}), 1)
        self.assertEqual(len(io.bus.writes), result["commands_sent"])
        raw = [np.asarray(rows[0]["applied_rad"]), *(q for q, _, _ in io.bus.writes)]
        limits = np.asarray(list(io.driver._config.max_vel_rad_s.values())) * .04
        self.assertTrue(np.all(np.abs(np.diff(raw, axis=0)) <= limits + 1e-10))

    def test_command_reference_moves_from_applied_target_but_policy_sees_measured_joints(self):
        io = LocalWeek9(self)
        io.bus.frozen = True
        rows, states = [], []

        def action(joint, _applied):
            states.append(joint.value.copy())
            return [.2, 0., 0., 0., 0., -.4]

        result = run_stream(io, {**io.control, "xyz_reference": "command"}, action, execute=True, duration=.4,
                            emit=rows.append, clock=io.clock.monotonic)
        self.assertEqual(result["reason"], "completed", result)
        last = [row for row in rows if row.get("phase") == "policy"][-1]
        np.testing.assert_array_equal(states[-1][:5], last["measured_rad"][:5])
        self.assertAlmostEqual(states[-1][5], last["measured_rad"][5], delta=.0016)  # Open jaws: within one tick.
        step = np.asarray(last["requested_tcp_xyz_m"]) - tcp_pose(last["applied_rad"])[0]
        np.testing.assert_allclose(step, [.2 * .008 * 1.6, 0., 0.], atol=1e-9)

    def test_measured_jaws_may_dip_three_mm_but_sent_targets_may_not(self):
        io = LocalWeek9(self)
        tip = WorktableClearance(0.).lowest_z(io.bus.q, *tcp_pose(io.bus.q)) * 1000
        higher = io.bus._sent_positions(io.bus.q + [0., -.2, 0., 0., 0., 0.])
        io.driver._worktable = WorktableClearance(tip + 2.)
        io.driver._check_target(None, higher)
        with self.assertRaisesRegex(ValueError, "fingertip_worktable_clearance"):
            io.driver._check_target(None, io.bus.q)
        io.driver._worktable = WorktableClearance(tip + 4.)
        with self.assertRaisesRegex(ValueError, "fingertip_worktable_clearance"):
            io.driver._check_target(None, higher)

    def test_target_on_a_joint_limit_is_not_rejected_by_tick_rounding(self):
        io = LocalWeek9(self)
        target = READY_RAD.copy()
        target[2] = io.driver._config.limit_rad["elbow_flex"][1]
        io.driver._check_target(target, io.bus._sent_positions(target))
        target[2] += .003
        with self.assertRaisesRegex(ValueError, "elbow_flex actuator target outside joint limits"):
            io.driver._check_target(target, io.bus._sent_positions(target))

    def test_policy_state_uses_applied_target(self):
        io = LocalWeek9(self)
        io.bus.frozen = True
        rows, states = [], []

        def action(joint, applied):
            states.append((joint.value.copy(), applied.value.copy()))
            return [.2, 0., 0., .4, 0., -.4]

        result = run_stream(io, io.control, action, execute=True, duration=1., applied_state=True,
                            emit=rows.append, clock=io.clock.monotonic)
        self.assertEqual(result["reason"], "completed", result)
        for state, applied in states:
            np.testing.assert_array_equal(state, applied)
        last = [row for row in rows if row.get("phase") == "policy"][-1]
        np.testing.assert_allclose(last["tcp_xyz_m"], tcp_pose(last["measured_rad"])[0])
        step = np.asarray(last["requested_tcp_xyz_m"]) - tcp_pose(last["applied_rad"])[0]
        np.testing.assert_allclose(step, [.2 * .008 * 1.6, 0., 0.], atol=1e-9)

    def test_prepare_holds_torque_until_policy_ends(self):
        io = LocalWeek9(self, OUTSIDE_START)
        io.driver._worktable = WorktableClearance(0.)
        rows, inference_times = [], []

        def action(joint, applied):
            self.assertTrue(io.bus.enabled)
            if not inference_times:
                self.assertLessEqual(np.max(np.abs(joint.value - READY_RAD)), READY_TOL_RAD)
                self.assertLessEqual(np.max(np.abs(applied.value - READY_RAD)), READY_TOL_RAD)
            inference_times.append(io.clock.seconds)
            # No camera detection on the first two attempts.
            return None if len(inference_times) <= 2 else [0., 0., 0., .1, 0., -.4]

        result = run_stream(io, io.control, action, execute=True, prepare=True, duration=.24,
                            worktable_z_mm=0., emit=rows.append, clock=io.clock.monotonic)
        self.assertEqual(result["reason"], "completed", result)
        self.assertTrue(result["policy_started"])
        self.assertTrue(result["hold_confirmed"])
        self.assertEqual(io.torque_requests, [True])
        self.assertLess(rows[0]["start_tcp_xyz_m"][0], io.driver._workspace[0, 0])
        self.assertGreater(rows[0]["goal_tcp_xyz_m"][0], io.driver._workspace[0, 0])
        phases = [row["phase"] for row in rows if "phase" in row]
        first = phases.index("policy")
        self.assertGreater(first, 2)
        np.testing.assert_allclose(io.commands[:first - 1], np.broadcast_to(READY_RAD, (first - 1, 6)))
        self.assertGreaterEqual(phases.count("policy"), 6)

    def test_workspace_exception_only_for_predefined_ready_goal_before_policy(self):
        for first_goal, preparing in ((READY_RAD, False), (OUTSIDE_START, True)):
            with self.subTest(goal=first_goal, preparing=preparing):
                io = LocalWeek9(self, OUTSIDE_START)
                io.set_torque(True)
                io.send_target(first_goal, preparing=preparing)
                io.send_target(READY_RAD, preparing=True)
                io.spin(.04)
                self.assertTrue(io.bus.enabled)
                self.assertIsNone(io.bus.applied)
                self.assertEqual(len(io.bus.writes), 0)

    def test_prepare_uses_fixed_waypoint_when_direct_path_hits_the_board(self):
        io = LocalWeek9(self, WAYPOINT_START)
        io.driver._worktable = WorktableClearance(0.)
        self.assertLess(tcp_pose(io.bus.q)[0][0], io.driver._workspace[0, 0])
        rows = []
        result = run_stream(io, io.control, lambda *_: [.1, 0., .1, 0., 0., -.4],
                            execute=True, prepare=True, worktable_z_mm=0., duration=.16,
                            emit=rows.append, clock=io.clock.monotonic)
        self.assertEqual(result["reason"], "completed", result)
        self.assertTrue(result["policy_started"])
        self.assertEqual(io.torque_requests, [True])
        np.testing.assert_array_equal(rows[0]["waypoint_rad"], READY_WAYPOINT_RAD)
        goals = {tuple(row["goal_rad"]) for row in rows if row.get("phase") == "prepare"}
        self.assertEqual(goals, {tuple(READY_RAD), tuple(READY_WAYPOINT_RAD)})
        np.testing.assert_array_equal(io.commands[0], READY_WAYPOINT_RAD)

    def test_prepare_stops_if_camera_never_recovers_or_operator_interrupts(self):
        for reason in ("prepare_input_timeout", "interrupted", "joint_feedback_unavailable"):
            with self.subTest(reason=reason):
                io = LocalWeek9(self)
                original_read = io.read

                def read(topic):
                    if reason == "joint_feedback_unavailable" and io.commands and topic == JOINT_TOPIC:
                        return None
                    return original_read(topic)

                def action(*_):
                    if reason == "interrupted":
                        raise KeyboardInterrupt
                    return None

                io.read = read
                result = run_stream(io, io.control, action, execute=True, prepare=True,
                                    emit=lambda _: None, clock=io.clock.monotonic)
                self.assertEqual(result["reason"], reason, result)
                self.assertFalse(result["policy_started"])
                self.assertTrue(result["hold_confirmed"])
                self.assertEqual(io.torque_requests, [True])

    def test_prepare_requires_clearance_and_stops_before_interfering_write(self):
        io = LocalWeek9(self)
        check = io.driver._worktable
        io.driver._worktable = None
        with self.assertRaisesRegex(RuntimeError, "worktable_z_required"):
            io.set_torque(True)
        io.driver._worktable = check
        start_tip_z = check.lowest_z(io.bus.q, *tcp_pose(io.bus.q))
        check.safe_z_m = start_tip_z
        with self.assertRaisesRegex(RuntimeError, "fingertip_worktable_clearance"):
            io.set_torque(True)
        self.assertFalse(io.bus.enabled)
        self.assertEqual(len(io.bus.writes), 0)

        ready_tip_z = check.lowest_z(READY_RAD, *tcp_pose(READY_RAD))
        self.assertGreater(start_tip_z, ready_tip_z)
        check.safe_z_m = (start_tip_z + ready_tip_z) / 2
        io.set_torque(True)
        for _ in range(18):
            io.send_target(READY_RAD, preparing=True)
            io.spin(.04)
        self.assertTrue(io.bus.enabled)
        self.assertIsNone(io.bus.applied)
        self.assertGreater(len(io.bus.writes), 0)
        np.testing.assert_allclose(io.commands[-1], READY_RAD)
        for raw, _, _ in io.bus.writes:
            sent = io.bus._sent_positions(raw)
            check.check(sent, *tcp_pose(sent))

    def test_week9_jaw_heights_match_mujoco_at_different_openings_and_tilts(self):
        import mujoco
        from pick_place_sac.env import PickPlaceEnv

        check = WorktableClearance(0.)
        self.assertEqual(check.safe_z_m, 0.)
        with PickPlaceEnv() as env:
            model, data = env.model, env.data
            joints = [int(model.joint(name).qposadr[0]) for name in JOINT_NAMES]
            meshes = [model.mesh(name).id for name in ("wrist_roll_follower_so101_v1", "moving_jaw_so101_v1")]
            for offset in ([0.] * 6, [0., .02, -.03, .9, .2, -.145], [0., 0., 0., 1., -.4, .35]):
                with self.subTest(offset=offset):
                    q = READY_RAD + offset
                    data.qpos[joints] = q
                    mujoco.mj_fwdPosition(model, data)
                    heights = []
                    for mesh in meshes:
                        geom = np.flatnonzero(model.geom_dataid == mesh)[0]
                        i = model.mesh_vertadr[mesh]
                        vertices = model.mesh_vert[i:i + model.mesh_vertnum[mesh]]
                        heights.append(np.min(vertices @ data.geom_xmat[geom].reshape(3, 3)[2]
                                              + data.geom_xpos[geom][2]))
                    base_z = data.site("baseframe").xpos[2]
                    self.assertAlmostEqual(check.lowest_z(q, *tcp_pose(q)), min(heights) - base_z, places=5)

    def test_watchdog_stops_on_command_loss_and_rejects_further_motion(self):
        io = LocalWeek9(self)
        io.set_torque(True)
        io.send_target(READY_RAD)
        for _ in range(6):
            io.spin(.1)
            # An invalid position is rejected by Week9 and cannot extend its motion window.
            io.send_target([99., *READY_RAD[1:]])
        self.assertTrue(io.bus.enabled)
        self.assertIsNone(io.bus.applied)
        writes = len(io.bus.writes)
        io.send_target(READY_RAD)
        io.spin(.1)
        self.assertEqual(len(io.bus.writes), writes)

    def test_watchdog_stops_when_encoder_feedback_is_lost(self):
        io = LocalWeek9(self)
        io.set_torque(True)
        io.missing_reads = True
        for _ in range(20):
            io.send_target(READY_RAD)
            io.spin(.04)
        self.assertTrue(io.bus.enabled)
        self.assertIsNone(io.bus.applied)

    def test_policy_timer_uses_latest_goal_and_one_fixed_step(self):
        io = LocalWeek9(self, READY_RAD)
        io.set_torque(True)
        prior = np.array(io.driver._commanded)
        io.send_target(prior + .05, policy=True)
        io.spin(.01)
        io.send_target(prior + .08, policy=True)
        self.assertFalse(io.bus.writes)
        io.spin(.025)
        self.assertEqual(len(io.bus.writes), 1)
        expected = prior + .04 * np.array(list(io.driver._config.max_vel_rad_s.values()))
        np.testing.assert_allclose(io.bus.writes[0][0], expected)
        io.spin(.12)
        self.assertEqual(len(io.bus.writes), 1)

    def test_policy_tcp_can_recover_below_nominal_z_only_with_worktable_clearance(self):
        q = READY_RAD + [0., .06, 0., 0., 0., 0.]
        io = LocalWeek9(self, q)
        self.assertLess(tcp_pose(io.bus.q)[0][2], .006)
        io.driver._worktable = WorktableClearance(0.)
        with self.assertRaisesRegex(RuntimeError, "fingertip_worktable_clearance"):
            io.set_torque(True)
        io.driver._worktable = WorktableClearance(-4.8495945)
        result = run_stream(io, io.control, lambda *_: [0., 0., .1, 0., 0., 0.],
                            execute=True, duration=.12, clock=io.clock.monotonic, emit=lambda _: None)
        self.assertEqual(result["reason"], "completed", result)
        self.assertTrue(result["hold_confirmed"])
        self.assertTrue(io.bus.writes)

    def test_pc_reports_driver_fault_and_hold_clears_queued_motion(self):
        io = LocalWeek9(self, READY_RAD)

        def goal(*_):
            return ready, dict(phase="policy")

        ready = READY_RAD.copy()
        io.bus.bus.write_positions = Mock(side_effect=RuntimeError("serial write error"))
        result = run_targets(io, goal, execute=True, clock=io.clock.monotonic, emit=lambda _: None)
        self.assertEqual(result["reason"], "applied_joint_feedback_unavailable")
        self.assertEqual(result["stop_reason"], "joint_write_failed: serial write error")
        self.assertTrue(result["hold_confirmed"])
        self.assertTrue(io.bus.enabled)
        self.assertEqual(io.bus.bus.write_positions.call_count, 1)
        self.assertEqual(io.torque_requests, [True])

    def test_uncertain_hold_blocks_rearm_and_closes_serial_without_torque_off(self):
        io = LocalWeek9(self)
        io.set_torque(True)
        io.bus.verify_hold = Mock(side_effect=RuntimeError("goal register unavailable"))
        confirmed, reason = io.hold()
        self.assertFalse(confirmed)
        self.assertIn("hold unconfirmed", reason)
        with self.assertRaisesRegex(RuntimeError, "hold unconfirmed"):
            io.set_torque(True)
        controller = SimpleNamespace(_connected=True, port_handler=SimpleNamespace(closePort=Mock()))
        io.bus.bus._controller = controller
        io.driver.stop()
        controller.port_handler.closePort.assert_called_once_with()
        self.assertFalse(controller._connected)
        self.assertTrue(io.bus.enabled)

    def test_preflight_checks_joints_and_worktable(self):
        check = ready_path_checker(yaml.safe_load(DEFAULT_CONTROL.read_text(encoding="utf-8")))
        with self.assertRaisesRegex(ValueError, "joint_outside_limits"):
            check(np.array([99., *READY_RAD[1:]]))
        with self.assertRaisesRegex(ValueError, "worktable"):
            ready_path([-.16244, 1.37782, -.2562, -1.48756, 1.10822, 1.63139], check)
        self.assertIsNone(ready_path(OUTSIDE_START, check)["waypoint_rad"])
        measured = ready_path_checker(yaml.safe_load(DEFAULT_CONTROL.read_text(encoding="utf-8")), 0.)
        np.testing.assert_array_equal(ready_path(WAYPOINT_START, measured)["waypoint_rad"], READY_WAYPOINT_RAD)

    def test_emergency_service_clears_target_and_verifies_torque_off(self):
        io = LocalWeek9(self)
        io.set_torque(True)
        io.send_target(READY_RAD)
        self.assertEqual(io.set_torque(False), "manual_stop")
        writes = len(io.bus.writes)
        io.spin(.2)
        self.assertFalse(io.bus.enabled)
        self.assertFalse(io.driver._targets)
        self.assertEqual(len(io.bus.writes), writes)


if __name__ == "__main__":
    unittest.main()
