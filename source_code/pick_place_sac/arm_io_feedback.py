"""Run the existing Jetson arm driver with transmitted-target feedback."""

import argparse
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import signal
import time
from xml.etree import ElementTree

import numpy as np
import yaml

from .real_robot_ik import DRIVER_SPEED_LIMITS_RAD_S, FIXED_TRANSFORMS, tcp_in_workspace, tcp_pose, transform_xyz_rpy
from .record_robot_feedback import JOINT_NAMES


APPLIED_TARGET_TOPIC = "/robot/applied_joint_targets"
WRIST_READBACK_SERVICE = "/robot/read_wrist_registers"
TARGET_TOPIC = "/joint_targets"
TORQUE_SERVICE = "/robot/set_torque"
HOLD_SERVICE = "/robot/hold"
READY_RAD = np.array([0., -.767, 1.515, 0., 0., .2])
READY_WAYPOINT_RAD = np.array([0., -1.067, 1.215, 0., 0., .2])
READY_TARGET_FRAME = "ready_pose"
POLICY_TARGET_FRAME = "policy_stream"
POLICY_PERIOD_S = .04
# Successful grasps measured the jaws 1.3-4.5 mm above the board, within the error of the FK. Sent targets get none.
MEASURED_TOLERANCE_M = .003
READY_SPEED_SCALE = 2.  # Moves before the policy starts. One factor for every joint keeps the checked path.
COMM_TIMEOUT_S = .5
DEFAULT_CONTROL = Path(__file__).resolve().parents[1] / "policies/sensor36_v11g_sac/policy_control.yaml"
TASK_CONFIG = Path(__file__).resolve().parents[1] / "pick_place_config.yaml"
ROBOT_MODEL = Path(__file__).resolve().parents[1] / "models/robot.xml"

# STS registers 40–66 cover torque, goal position, present position and moving.
STS_POSITION_P = 21
STS_TORQUE_ENABLE = 40
STS_GOAL_POSITION = 42
STS_LOCK = 55
STS_PRESENT_POSITION = 56
STS_MOVING = 66
# The stored gain of 16 left the raised shoulder 0.086 rad low. 32 left it 0.034 rad low.
ARM_POSITION_P = 32
# Added to the servo angles to match the model. Pan and elbow: fitted to a side photo of the held arm and to the
# jaws closed by hand on the cube. Gripper: it holds the 25 mm cube at 0.286 rad, against 0.138 rad in the model.
ZERO_OFFSET_RAD = {"shoulder_pan": .066, "elbow_flex": .098, "gripper": -.148}


def load_worktable_z_mm(*, path=TASK_CONFIG):
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)["robot"].get("worktable_z_mm")
    if value is None:
        # The bundled Week9-derived scene aligns baseframe with the world frame.
        scene = ElementTree.parse(ROBOT_MODEL.with_name("physicai_arm.xml"))
        floor = scene.find("./worldbody/geom[@name='floor'][@type='box']")
        if floor is None or any(axis in floor.attrib for axis in ("quat", "euler", "axisangle", "xyaxes", "zaxis")):
            raise ValueError("The worktable model must provide a horizontal floor box")
        _, _, center_z = map(float, floor.attrib["pos"].split())
        _, _, half_height = map(float, floor.attrib["size"].split())
        value = (center_z + half_height) * 1000.
    if type(value) not in (int, float) or not np.isfinite(value):
        raise ValueError(f"robot.worktable_z_mm in {path} must be null or a finite height in mm")
    return float(value)


class AppliedTargetBus:
    """Report the actuator setpoints written by the existing serial bus."""

    def __init__(self, bus, names):
        self.bus = bus
        self.names = tuple(names)
        self.report = None
        self.last_read_s = None
        self.write_error = None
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

    def set_arm_gain(self):
        """Set the arm joint P gain. The lock keeps the value stored in the servo unchanged."""
        packet = self.bus._controller.packet_handler
        for name in self.names[:5]:
            servo_id = self.bus.config.servo_id[name]
            packet.write1ByteTxRx(servo_id, STS_LOCK, 1)
            packet.write1ByteTxRx(servo_id, STS_POSITION_P, ARM_POSITION_P)
            if packet.read1ByteTxRx(servo_id, STS_POSITION_P)[0] != ARM_POSITION_P:
                raise RuntimeError(f"Could not set the P gain of {name}")

    def verify_hold(self, positions):
        packet = self.bus._controller.packet_handler
        for name, angle in zip(self.names, positions, strict=True):
            servo_id = self.bus.config.servo_id[name]
            torque, result, error = packet.read1ByteTxRx(servo_id, STS_TORQUE_ENABLE)
            if result != 0 or error != 0 or torque != 1:
                raise RuntimeError(f"Could not confirm torque ON for {name}")
            data, result, error = packet.readTxRx(servo_id, STS_GOAL_POSITION, 2)
            if (result != 0 or error != 0 or len(data) != 2
                    or int.from_bytes(bytes(data), 'little') != self.bus.rad_to_tick(name, angle)):
                raise RuntimeError(f"Could not confirm held target for {name}")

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
        except Exception as exc:
            self.write_error = exc
            self._emit(None)
            raise
        self.write_error = None
        self._emit(sent)

    def enable_torque_at_current_pose(self, speed, acceleration):
        try:
            positions = self.bus.enable_torque_at_current_pose(speed, acceleration)
        except Exception:
            self._emit(None)
            raise
        self._emit(self._sent_positions(positions))
        self.write_error = None
        return positions

    def disable_torque(self):
        try:
            self.bus.disable_torque()
        finally:
            self._emit(None)

    def close(self):
        # SDK disconnect() and its destructor disable torque. Close only the serial port.
        controller = self.bus._controller
        if controller is not None:
            controller._connected = False
            controller.port_handler.closePort()
            self.bus._controller = None


def _model_pose(node):
    pos = np.fromstring(node.get("pos", "0 0 0"), sep=" ")
    quat = np.fromstring(node.get("quat", "1 0 0 0"), sep=" ")
    w, *xyz = quat / np.linalg.norm(quat)
    axis = np.asarray(xyz)
    # MuJoCo quaternions are wxyz. Return the transformed basis vectors as rows.
    basis = np.eye(3)
    cross = np.cross(axis, basis)
    return pos, basis + 2 * np.cross(axis, cross + w * basis)


@lru_cache(maxsize=1)
def _jaw_geometry():
    """Read the two Week9 meshes once without loading MuJoCo on Jetson."""
    model = ElementTree.parse(ROBOT_MODEL).getroot()
    wrist = model.find(".//body[@name='gripper']")
    moving_jaw = wrist.find("body[@name='moving_jaw_so101_v1']")
    mesh_dir = ROBOT_MODEL.parent / model.find("compiler").get("meshdir")
    triangle = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])

    def vertices(link, name):
        geom = link.find(f"geom[@mesh='{name}']")
        pos, basis = _model_pose(geom)
        data = (mesh_dir / f"{name}.stl").read_bytes()
        count = int.from_bytes(data[80:84], "little")
        if count == 0 or len(data) != 84 + triangle.itemsize * count:
            raise ValueError(f"Invalid Week9 STL: {name}")
        points = np.frombuffer(data, dtype=triangle, offset=84)["vertices"].reshape(-1, 3)
        if not np.isfinite(points).all():
            raise ValueError(f"Nonfinite Week9 STL vertices: {name}")
        return np.unique(points, axis=0) @ basis + pos

    return (vertices(wrist, "wrist_roll_follower_so101_v1"),
            vertices(moving_jaw, "moving_jaw_so101_v1"), *_model_pose(moving_jaw))


class WorktableInterference(ValueError):
    pass


class WorktableClearance:
    """Compare the Week9 jaw geometry against the configured safe Z plane."""

    def __init__(self, safe_z_mm):
        if not np.isfinite(safe_z_mm):
            raise ValueError("Worktable Z must be finite")
        self.safe_z_m = safe_z_mm / 1000.
        self.fixed, self.moving, self.hinge_pos, self.hinge_basis = _jaw_geometry()

    def lowest_z(self, joints, xyz, orientation):
        wrist_to_tcp = FIXED_TRANSFORMS[-1]
        wrist_up = wrist_to_tcp[:3, :3] @ orientation[2]
        wrist_z = xyz[2] - wrist_to_tcp[:3, 3] @ wrist_up
        jaw = transform_xyz_rpy((0., 0., 0.), (0., 0., joints[5]))[:3, :3]
        moving_up = jaw.T @ (self.hinge_basis @ wrist_up)
        fixed_z = np.min(np.einsum("ij,j->i", self.fixed, wrist_up))
        moving_z = self.hinge_pos @ wrist_up + np.min(np.einsum("ij,j->i", self.moving, moving_up))
        return wrist_z + min(fixed_z, moving_z)

    def check(self, joints, xyz, orientation, tolerance_m=0.):
        if xyz[2] <= self.safe_z_m:
            raise WorktableInterference("tcp_worktable_clearance")
        clearance = self.lowest_z(joints, xyz, orientation) - self.safe_z_m
        if not np.isfinite(clearance) or clearance <= -tolerance_m:
            raise WorktableInterference(f"fingertip_worktable_clearance: {clearance * 1000:.2f} mm to safe plane")


class ArmWatchdogMixin:
    """Use Week9 joint targets and stop locally when commands or feedback stop."""

    def __init__(self, bus, config, *, workspace, worktable=None):
        from rclpy.clock import Clock, ClockType

        # Week9 sends OFF during startup. Only enter its initializer if the arm is already off.
        bus.verify_torque_off()
        super().__init__(bus, config)
        self._workspace = np.asarray(workspace, dtype=float)
        self._worktable = worktable
        self._last_target_at = None
        self._enforce_workspace = False
        self._policy_stream = False
        self._ready_hz = config.control_hz
        self._policy_vel = config.max_vel_rad_s
        self._ready_vel = {name: READY_SPEED_SCALE * speed for name, speed in config.max_vel_rad_s.items()}
        self._config = replace(self._config, max_vel_rad_s=self._ready_vel)
        self._stop_reason = None
        self._hold_uncertain = False
        self._bus.check_target = self._check_target
        self.destroy_timer(self._control_timer)
        clock = Clock(clock_type=ClockType.STEADY_TIME)
        self._control_timer = self.create_timer(1. / config.control_hz, self._control_step, clock=clock)

    def _check_target(self, _raw, sent):
        xyz, orientation = tcp_pose(sent)
        if self._enforce_workspace and not tcp_in_workspace(xyz, self._workspace, check_min_z=False):
            raise ValueError("tcp_outside_workspace")
        half_tick = np.pi / self._config.ticks_per_rev  # A target on the limit can round past it.
        for name, angle in zip(self._config.joint_names, sent, strict=True):
            low, high = self._config.limit_rad[name]
            if not low - half_tick <= angle <= high + half_tick:
                raise ValueError(f"{name} actuator target outside joint limits")
        if self._worktable is None:
            raise ValueError("worktable_z_required")
        self._worktable.check(sent, xyz, orientation)
        if not np.array_equal(self._measured, sent):
            self._worktable.check(self._measured, *tcp_pose(self._measured), MEASURED_TOLERANCE_M)

    @staticmethod
    def _stale(stamp, now):
        return stamp is None or now - stamp >= COMM_TIMEOUT_S

    def _watchdog_reason(self, now):
        if self._stale(self._last_target_at, now):
            return "joint_target_timeout"
        if self._stale(self._bus.last_read_s, now):
            return "joint_feedback_timeout"
        return None

    def _set_policy_stream(self, policy):
        if policy != self._policy_stream:
            hz = 1. / POLICY_PERIOD_S if policy else self._ready_hz
            self._config = replace(self._config, control_hz=hz,
                                   max_vel_rad_s=self._policy_vel if policy else self._ready_vel)
            self._control_timer.timer_period_ns = round(1e9 / hz)
            self._policy_stream = policy

    def _on_target(self, message):
        if not self._torque_enabled or self._stop_reason is not None:
            return
        now = time.monotonic()
        if reason := self._watchdog_reason(now):
            self._freeze_motion(reason)
            return
        frame = message.header.frame_id
        if frame == POLICY_TARGET_FRAME and tuple(message.name) != JOINT_NAMES:
            return
        # Week9 sets this flag only when it accepts the JointState.
        was_moving = self._moving_to_target
        self._moving_to_target = False
        super()._on_target(message)
        if self._moving_to_target:
            self._last_target_at = now
            self._enforce_workspace = self._enforce_workspace or not (
                frame == READY_TARGET_FRAME and tuple(message.name) == JOINT_NAMES
                and any(np.array_equal(message.position, goal) for goal in (READY_RAD, READY_WAYPOINT_RAD))
            )
            self._set_policy_stream(frame == POLICY_TARGET_FRAME)
        else:
            self._moving_to_target = was_moving

    def _freeze_motion(self, reason):
        self._moving_to_target = False
        self._targets.clear()
        if self._stop_reason is None:
            self._stop_reason = reason
            self._bus._emit(None)
            self.get_logger().warning(reason)

    def _on_hold(self, _request, response):
        self._freeze_motion("holding")
        response.message = self._stop_reason
        try:
            if not self._torque_enabled or self._commanded is None:
                raise RuntimeError("no energized target")
            self._bus.verify_hold(self._commanded)
        except Exception as exc:
            self._hold_uncertain = self._hold_uncertain or self._torque_enabled
            response.success = False
            response.message += f": hold unconfirmed: {exc}"
        else:
            self._hold_uncertain = False
            response.success = True
        return response

    def _on_set_torque(self, request, response):
        if not request.data:
            self._freeze_motion("manual_stop")
            try:
                self._bus.disable_torque()
                self._bus.verify_torque_off()
            except Exception as exc:
                self._hold_uncertain = True
                response.success, response.message = False, f"torque off unconfirmed: {exc}"
            else:
                self._torque_enabled = self._hold_uncertain = False
                self._commanded = None
                response.success, response.message = True, "manual_stop"
            return response
        if self._hold_uncertain:
            response.success, response.message = False, f"{self._stop_reason}: hold unconfirmed"
            return response
        if self._torque_enabled and self._stop_reason is None:
            return super()._on_set_torque(request, response)
        if self._stale(self._bus.last_read_s, time.monotonic()):
            response.success, response.message = False, "joint_feedback_unavailable"
            return response
        # Week9 enables torque at the measured pose before receiving the first motion goal.
        self._enforce_workspace = False
        try:
            prior = self._commanded if self._torque_enabled else self._measured
            self._check_target(prior, self._bus._sent_positions(prior))
        except ValueError as exc:
            response.success, response.message = False, str(exc)
            return response
        self._set_policy_stream(False)
        if self._torque_enabled:
            try:
                self._bus.verify_hold(prior)
            except Exception as exc:
                self._hold_uncertain = True
                response.success, response.message = False, f"{self._stop_reason}: hold unconfirmed: {exc}"
                return response
            self._bus.write_error = None
            response.success, response.message = True, "resumed_from_hold"
            self._bus._emit(self._bus._sent_positions(prior))
        else:
            response = super()._on_set_torque(request, response)
        if response.success:
            self._stop_reason = None
            self._last_target_at = time.monotonic()
            self._targets = dict(zip(JOINT_NAMES, self._commanded, strict=True))
        else:
            self._stop_reason = None
            self._hold_uncertain = True
            self._freeze_motion(response.message)
        return response

    def _control_step(self):
        if not self._torque_enabled or self._stop_reason is not None:
            return
        if reason := self._watchdog_reason(time.monotonic()):
            self._freeze_motion(reason)
        elif not self._policy_stream or self._moving_to_target:
            super()._control_step()
            if self._bus.write_error is not None:
                self._hold_uncertain = True
                self._freeze_motion(f"joint_write_failed: {self._bus.write_error}")
            elif self._policy_stream:
                # The trained controller applies one fixed step per Action.
                self._moving_to_target = False

    def stop(self):
        try:
            self._freeze_motion("shutdown")
        finally:
            self._bus.close()


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=DEFAULT_CONTROL,
                        help="Policy control YAML for the TCP workspace")
    options, ros_args = parser.parse_known_args(args)
    workspace = yaml.safe_load(options.control.read_text(encoding="utf-8"))["tcp_workspace_m"]
    try:
        worktable_z_mm = load_worktable_z_mm()
        worktable = WorktableClearance(worktable_z_mm)
    except (OSError, ValueError, AttributeError, KeyError, yaml.YAMLError, ElementTree.ParseError) as exc:
        parser.error(f"Cannot configure worktable check: {exc}")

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
        config = replace(config, zero_offset_rad={**config.zero_offset_rad, **ZERO_OFFSET_RAD},
                         max_vel_rad_s={
            name: min(config.max_vel_rad_s[name], speed)
            for name, speed in zip(config.joint_names, DRIVER_SPEED_LIMITS_RAD_S, strict=True)
        })
        bus = AppliedTargetBus(FeetechBus(config), config.joint_names)
        bus.set_arm_gain()
        node = ArmIo(bus, config, workspace=workspace, worktable=worktable)
        node.get_logger().info(f"Arm P gain: {ARM_POSITION_P}")
        node.get_logger().info(f"Jaw safety plane: {worktable_z_mm:g} mm in base_link")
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
        node.create_service(Trigger, HOLD_SERVICE, node._on_hold)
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
                bus.close()
        finally:
            if node is not None:
                node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    main()
