"""Run the existing Jetson arm driver with transmitted-target feedback."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import signal
import time


APPLIED_TARGET_TOPIC = "/robot/applied_joint_targets"
WRIST_READBACK_SERVICE = "/robot/read_wrist_registers"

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


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--diagnostic", action="store_true", help="Use the guarded one-shot diagnostic topics")
    modes.add_argument("--policy-control", action="store_true", help="Accept guarded 40 ms policy targets")
    parser.add_argument("--action-session", action="store_true", help="Allow sequential targets in one diagnostic session")
    parser.add_argument("--workspace-entry", action="store_true", help="Allow bounded inward diagnostic steps")
    parser.add_argument("--ready-pose", action="store_true", help="Allow bounded ready-pose target accumulation")
    parser.add_argument("--diagnostic-control", type=Path, help="Control YAML shared with the diagnostic client")
    options, ros_args = parser.parse_known_args(args)
    if options.diagnostic_control is not None and not (options.diagnostic or options.policy_control):
        parser.error("--diagnostic-control requires --diagnostic or --policy-control")
    if options.action_session and not options.diagnostic:
        parser.error("--action-session requires --diagnostic")
    if options.workspace_entry and not options.action_session:
        parser.error("--workspace-entry requires --diagnostic --action-session")
    if options.ready_pose and (not options.action_session or options.workspace_entry):
        parser.error("--ready-pose requires --diagnostic --action-session without --workspace-entry")

    import rclpy
    from ament_index_python.packages import get_package_share_directory
    from rclpy.executors import ExternalShutdownException
    from sensor_msgs.msg import JointState
    from std_srvs.srv import Trigger
    from week09_mujoco_ros.arm_io import ArmIoNode
    from week09_mujoco_ros.hardware_interface import FeetechBus, load_joint_config

    driver_type = ArmIoNode
    kwargs = {}
    if options.diagnostic or options.policy_control:
        from .diagnostic_arm import DiagnosticArmMixin
        from .diagnostic_protocol import DEFAULT_CONTROL, Profile, SPEED_RAD_S

        class DiagnosticArmIo(DiagnosticArmMixin, ArmIoNode):
            pass

        driver_type = DiagnosticArmIo
        kwargs["profile"] = Profile.load(options.diagnostic_control or DEFAULT_CONTROL)
        kwargs["action_session"] = options.action_session
        kwargs["policy_control"] = options.policy_control
        kwargs["workspace_entry"] = options.workspace_entry
        kwargs["ready_pose"] = options.ready_pose
    rclpy.init(args=ros_args)
    bus = node = None
    try:
        share = Path(get_package_share_directory("week09_mujoco_ros"))
        config = load_joint_config(str(share / "config" / "joints.yaml"))
        if options.policy_control:
            from .real_robot_ik import DRIVER_SPEED_LIMITS_RAD_S

            config = replace(config, max_vel_rad_s={
                name: min(config.max_vel_rad_s[name], speed)
                for name, speed in zip(config.joint_names, DRIVER_SPEED_LIMITS_RAD_S, strict=True)
            })
        elif options.diagnostic:
            config = replace(config, max_vel_rad_s={
                name: min(speed, SPEED_RAD_S) for name, speed in config.max_vel_rad_s.items()
            })
        bus = AppliedTargetBus(FeetechBus(config), config.joint_names)
        node = driver_type(bus, config, **kwargs)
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
