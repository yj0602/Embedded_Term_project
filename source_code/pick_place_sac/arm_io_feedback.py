"""Run the existing Jetson arm driver with transmitted-target feedback."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import signal
import time

import numpy as np
import yaml

from .real_robot_ik import DRIVER_SPEED_LIMITS_RAD_S, FIXED_TRANSFORMS, tcp_pose, transform_xyz_rpy
from .record_robot_feedback import JOINT_NAMES


APPLIED_TARGET_TOPIC = "/robot/applied_joint_targets"
WRIST_READBACK_SERVICE = "/robot/read_wrist_registers"
TARGET_TOPIC = "/joint_targets"
TORQUE_SERVICE = "/robot/set_torque"
COMM_TIMEOUT_S = .5
DEFAULT_CONTROL = Path(__file__).resolve().parents[1] / "policies/sensor36_v11g_sac/policy_control.yaml"

# STS registers 40–66 cover torque, goal position, present position and moving.
STS_TORQUE_ENABLE = 40
STS_GOAL_POSITION = 42
STS_PRESENT_POSITION = 56
STS_MOVING = 66


class AppliedTargetBus:
    """Report the actuator setpoints written by the existing serial bus."""

    def __init__(self, bus, names):
        self.bus = bus
        self.names = tuple(names)
        self.report = None
        self.last_read_s = None
        self.write_failed = False
        self.check_target = None

    def _emit(self, positions):
        if self.report is not None:
            self.report(positions)

    def _sent_positions(self, positions):
        return [
            self.bus.tick_to_rad(name, self.bus.rad_to_tick(name, angle))
            for name, angle in zip(self.names, positions)
        ]

    def read_positions(self):
        positions = self.bus.read_positions()
        self.last_read_s = time.monotonic()
        return positions

    def verify_torque_off(self):
        packet = self.bus._controller.packet_handler
        for name in self.names:
            servo_id = self.bus.config.servo_id[name]
            value, result, error = packet.read1ByteTxRx(servo_id, STS_TORQUE_ENABLE)
            if result != 0 or error != 0 or value != 0:
                raise RuntimeError(f"Could not confirm torque OFF for {name} (servo {servo_id})")

    def read_wrist_registers(self):
        servo_id = self.bus.config.servo_id["wrist_roll"]
        packet = self.bus._controller.packet_handler
        length = STS_MOVING - STS_TORQUE_ENABLE + 1
        data, result, error = packet.readTxRx(servo_id, STS_TORQUE_ENABLE, length)
        if result != 0:
            raise RuntimeError(f"Servo {servo_id} register read failed: {packet.getTxRxResult(result)}")
        if len(data) != length:
            raise RuntimeError(f"Servo {servo_id} returned {len(data)} of {length} register bytes")

        def byte(address):
            return data[address - STS_TORQUE_ENABLE]

        def position(address):
            word = byte(address) | (byte(address + 1) << 8)
            return packet.scs_tohost(word, 15)

        return {
            "servo_id": servo_id,
            "torque_enable": byte(STS_TORQUE_ENABLE),
            "goal_ticks": position(STS_GOAL_POSITION),
            "present_ticks": position(STS_PRESENT_POSITION),
            "moving": byte(STS_MOVING),
            "servo_error": error,
        }

    def write_positions(self, positions, speed, acceleration):
        try:
            sent = self._sent_positions(positions)
            if self.check_target is not None:
                self.check_target(positions, sent)
            self.bus.write_positions(positions, speed, acceleration)
        except Exception:
            self.write_failed = True
            self._emit(None)
            raise
        self.write_failed = False
        self._emit(sent)

    def enable_torque_at_current_pose(self, speed, acceleration):
        try:
            positions = self.bus.enable_torque_at_current_pose(speed, acceleration)
        except Exception:
            self._emit(None)
            raise
        self._emit(self._sent_positions(positions))
        self.write_failed = False
        return positions

    def disable_torque(self):
        try:
            self.bus.disable_torque()
        finally:
            self._emit(None)

    def close(self):
        self.bus.close()


class WorktableClearance:
    """Calibrated lower finger surfaces in the course FK's TCP frame."""

    # Moving jaw hinge from robot.xml, expressed in the course TCP frame.
    _wrist_to_tcp = FIXED_TRANSFORMS[-1]
    _pivot_tcp = _wrist_to_tcp[:3, :3].T @ (np.array([.0202, .0188, -.0234]) - _wrist_to_tcp[:3, 3])

    def __init__(self, calibration):
        if calibration["frame_id"] != "base_link":
            raise ValueError("Worktable calibration must use base_link")
        self.table_z = float(calibration["worktable_z_m"])
        self.margin = float(calibration["clearance_m"])
        self.reference = float(calibration["moving_jaw_reference_rad"])
        self.fixed = np.asarray(calibration["fixed_tip_points_tcp_m"], dtype=float)
        moving = np.asarray(calibration["moving_tip_points_tcp_m"], dtype=float)
        if (not np.isfinite([self.table_z, self.margin, self.reference]).all() or self.margin <= 0
                or any(p.ndim != 2 or p.shape[1] != 3 or len(p) == 0 or not np.isfinite(p).all()
                       for p in (self.fixed, moving))):
            raise ValueError("Worktable calibration needs finite 3D finger points and a positive clearance")
        self.moving_from_pivot = moving - self._pivot_tcp

    def check(self, joints, xyz, orientation):
        # The moving jaw rotates about the negative Y axis of the course TCP.
        jaw = transform_xyz_rpy((0., 0., 0.), (0., self.reference - joints[5], 0.))[:3, :3]
        moving = self.moving_from_pivot @ jaw.T + self._pivot_tcp
        lowest = min(np.min(self.fixed @ orientation[2]), np.min(moving @ orientation[2]))
        clearance = xyz[2] + lowest - self.table_z
        if not np.isfinite(clearance) or clearance < self.margin:
            raise ValueError(f"fingertip_worktable_clearance: {clearance * 1000:.2f} mm"
                             f" (minimum {self.margin * 1000:.2f} mm)")


class ArmWatchdogMixin:
    """Use Week9 joint targets and stop locally when commands or feedback stop."""

    def __init__(self, bus, config, *, workspace, worktable=None):
        from rclpy.clock import Clock, ClockType

        super().__init__(bus, config)
        self._workspace = np.asarray(workspace, dtype=float)
        self._worktable = worktable
        self._last_target_at = None
        self._bus.check_target = self._check_target
        self._bus.verify_torque_off()
        self.destroy_timer(self._control_timer)
        clock = Clock(clock_type=ClockType.STEADY_TIME)
        self._control_timer = self.create_timer(1. / config.control_hz, self._control_step, clock=clock)

    def _check_target(self, _raw, sent):
        xyz, orientation = tcp_pose(sent)
        if np.any((xyz < self._workspace[:, 0]) | (xyz > self._workspace[:, 1])):
            raise ValueError("tcp_outside_workspace")
        for name, angle in zip(self._config.joint_names, sent, strict=True):
            low, high = self._config.limit_rad[name]
            if not low <= angle <= high:
                raise ValueError(f"{name} actuator target outside joint limits")
        if self._worktable is None:
            raise ValueError("worktable_calibration_required")
        self._worktable.check(sent, xyz, orientation)
        if not np.array_equal(self._measured, sent):
            self._worktable.check(self._measured, *tcp_pose(self._measured))

    @staticmethod
    def _stale(stamp, now):
        return stamp is None or now - stamp >= COMM_TIMEOUT_S

    def _on_target(self, message):
        if not self._torque_enabled:
            return
        now = time.monotonic()
        if self._stale(self._last_target_at, now) or self._stale(self._bus.last_read_s, now):
            self._stop_motion("communication_lost")
            return
        # Week9 sets this flag only when it accepts the JointState.
        was_moving = self._moving_to_target
        self._moving_to_target = False
        super()._on_target(message)
        if self._moving_to_target:
            self._last_target_at = now
        else:
            self._moving_to_target = was_moving

    def _stop_motion(self, reason):
        self._torque_enabled = self._moving_to_target = False
        self._commanded = self._last_target_at = None
        self._targets.clear()
        try:
            self._bus.disable_torque()
            self._bus.verify_torque_off()
        except Exception as exc:
            message = f"{reason}: torque off unconfirmed: {exc}"
            self.get_logger().error(message)
            return False, message
        self.get_logger().warning(reason)
        return True, reason

    def _on_set_torque(self, request, response):
        if not request.data:
            response.success, response.message = self._stop_motion("manual_stop")
            return response
        if self._torque_enabled:
            return super()._on_set_torque(request, response)
        if self._stale(self._bus.last_read_s, time.monotonic()):
            response.success, response.message = False, "joint_feedback_unavailable"
            return response
        try:
            self._check_target(self._measured, self._measured)
        except ValueError as exc:
            response.success, response.message = False, str(exc)
            return response
        response = super()._on_set_torque(request, response)
        if response.success:
            self._last_target_at = time.monotonic()
        else:
            self._stop_motion("torque_enable_failed")
        return response

    def _control_step(self):
        if not self._torque_enabled:
            return
        now = time.monotonic()
        if self._stale(self._last_target_at, now):
            self._stop_motion("joint_target_timeout")
        elif self._stale(self._bus.last_read_s, now):
            self._stop_motion("joint_feedback_timeout")
        else:
            super()._control_step()
            if self._bus.write_failed:
                self._stop_motion("joint_write_failed")

    def stop(self):
        try:
            self._stop_motion("shutdown")
        finally:
            self._bus.close()


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=DEFAULT_CONTROL,
                        help="Policy control YAML for the TCP workspace")
    parser.add_argument("--worktable-calibration", type=Path,
                        help="Measured table and fingertip geometry JSON. Required to enable torque.")
    options, ros_args = parser.parse_known_args(args)
    workspace = yaml.safe_load(options.control.read_text(encoding="utf-8"))["tcp_workspace_m"]
    worktable = None
    if options.worktable_calibration is not None:
        try:
            worktable = WorktableClearance(json.loads(options.worktable_calibration.read_text(encoding="utf-8")))
        except (OSError, KeyError, TypeError, ValueError) as exc:
            parser.error(f"Invalid worktable calibration: {exc}")

    import rclpy
    from ament_index_python.packages import get_package_share_directory
    from rclpy.executors import ExternalShutdownException
    from sensor_msgs.msg import JointState
    from std_srvs.srv import Trigger
    from week09_mujoco_ros.arm_io import ArmIoNode
    from week09_mujoco_ros.hardware_interface import FeetechBus, load_joint_config

    class ArmIo(ArmWatchdogMixin, ArmIoNode):
        pass

    rclpy.init(args=ros_args)
    bus = node = None
    try:
        share = Path(get_package_share_directory("week09_mujoco_ros"))
        config = load_joint_config(str(share / "config" / "joints.yaml"))
        if tuple(config.joint_names) != JOINT_NAMES:
            raise ValueError("Unexpected Week9 joint order")
        config = replace(config, max_vel_rad_s={
            name: min(config.max_vel_rad_s[name], speed)
            for name, speed in zip(config.joint_names, DRIVER_SPEED_LIMITS_RAD_S, strict=True)
        })
        bus = AppliedTargetBus(FeetechBus(config), config.joint_names)
        node = ArmIo(bus, config, workspace=workspace, worktable=worktable)
        if worktable is None:
            node.get_logger().warning("Feedback only: pass --worktable-calibration to enable torque")
        publisher = node.create_publisher(JointState, APPLIED_TARGET_TOPIC, 10)

        def publish(positions):
            if not rclpy.ok():
                return
            try:
                message = JointState()
                message.header.stamp = node.get_clock().now().to_msg()
                message.name = list(bus.names)
                # An empty vector invalidates the previous target on torque-off or write failure.
                message.position = [] if positions is None else positions
                publisher.publish(message)
            except Exception as exc:
                node.get_logger().error(f"Applied-target feedback failed: {exc}")

        def read_wrist(_request, response):
            try:
                registers = bus.read_wrist_registers()
            except Exception as exc:
                response.success = False
                response.message = str(exc)
                return response
            registers["stamp_ns"] = node.get_clock().now().nanoseconds
            response.success = True
            response.message = json.dumps(registers)
            return response

        # ArmIoNode and this service share the same single-threaded executor and bus.
        node.create_service(Trigger, WRIST_READBACK_SERVICE, read_wrist)
        bus.report = publish
        publish(None)
        node.get_logger().info(f"Publishing transmitted targets on {APPLIED_TARGET_TOPIC}")
        node.get_logger().info(f"Read-only wrist registers available on {WRIST_READBACK_SERVICE}")
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            if node is not None:
                node.stop()
            elif bus is not None:
                try:
                    bus.disable_torque()
                finally:
                    bus.close()
        finally:
            if node is not None:
                node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    main()
