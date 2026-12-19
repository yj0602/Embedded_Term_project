"""Replay recorded physical feedback through SAC and the course robot's IK."""

import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import yaml

from .inference import ACTION_SIZE, CONTRACT, SACInference, normalized_vector
from .observation import CubeDetection, PolicyObservation
from .real_robot_feedback import NS_PER_SECOND, aligned_feedback, positive_ns, read_jsonl, vector
from .real_robot_ik import preview_target, tcp_in_workspace, tcp_kinematics
from .record_robot_feedback import JOINT_NAMES


DEFAULT_TASK = Path(__file__).resolve().parents[1] / "pick_place_config.yaml"
JOINT_LIMIT_TOL_RAD = .01
FK_POSITION_TOLERANCE_M = 0.005
FK_AXIS_TOLERANCE_RAD = math.radians(5)
STATIONARY_MAX_RAD_S = 0.10
STATIONARY_DRIFT_RAD = 0.02


class ReplayVision:
    """Offer B's recorded cube detections when available on the robot's ROS clock."""

    def __init__(self, records):
        entries = []
        for record in records:
            stamp = record.get("stamp_s")
            if isinstance(stamp, (int, float)) and math.isfinite(stamp) and stamp > 0:
                capture_ns = round(stamp * NS_PER_SECOND)
                arrival_ns = positive_ns(record, "received_ros_ns") or capture_ns
                entries.append((arrival_ns, capture_ns, record))
        entries.sort(key=lambda entry: entry[0])
        self.entries = entries
        self.arrivals = [entry[0] for entry in entries]
        self.detection = None

    def update(self, frame):
        self.detection = None
        index = bisect_right(self.arrivals, frame.received_ros_ns) - 1
        if index < 0:
            return
        _, capture_ns, record = self.entries[index]
        xyz = vector(record.get("center_xyz_m"), 3)
        yaw = record.get("yaw_rad")
        captured_at_s = frame.time_s - (frame.stamp_ns - capture_ns) / NS_PER_SECOND
        if (
            record.get("valid") is True and record.get("frame_id") == "base_link"
            and xyz is not None and isinstance(yaw, (int, float)) and math.isfinite(yaw)
            and 0 <= captured_at_s <= frame.time_s
        ):
            self.detection = CubeDetection(xyz[:2], float(yaw), captured_at_s)

    def detect(self):
        return self.detection


class RobotDryRun:
    def __init__(self, run_dir, *, period_s, vision_records=(), assume_stationary_hold=False):
        run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        self.config = yaml.safe_load((run_dir / "policy_control.yaml").read_text(encoding="utf-8"))
        task = yaml.safe_load(DEFAULT_TASK.read_text(encoding="utf-8"))
        low = vector(run.get("effective_joint_low_rad"), 6)
        high = vector(run.get("effective_joint_high_rad"), 6)
        workspace = np.asarray(self.config["tcp_workspace_m"], dtype=float)
        if (
            run.get("contract") != CONTRACT or low is None or high is None or np.any(low >= high)
            or workspace.shape != (3, 2) or not np.isfinite(workspace).all()
            or np.any(workspace[:, 0] >= workspace[:, 1])
        ):
            raise ValueError("Invalid policy contract or normalization bounds in run directory")
        self.limits = low, high
        self.workspace = workspace
        self.trained_period_s = float(run["control_period_s"])
        self.preview_period_s = period_s
        self.max_time_s = float(task["episode"]["max_physics_time_s"])
        bounds = SimpleNamespace(low=low, high=high, workspace=workspace)
        self.observation = PolicyObservation(
            bounds, task["target"]["center_xy_m"], self.max_time_s, self.config["observation"]
        )
        self.policy = SACInference(run_dir / "policy_final.zip")
        self.vision = ReplayVision(vision_records)
        self.assume_stationary_hold = assume_stationary_hold
        self.hold_reference = None

    def preview(self, frame, *, action_only=False):
        result = {
            "mode": "real_robot_replay", "hardware_output": False, "contract": CONTRACT,
            "stamp_ns": frame.stamp_ns, "pose_stamp_ns": frame.pose_stamp_ns,
            "episode_time_s": frame.time_s, "velocity_source": frame.velocity_source,
            "joint_position_rad": None if frame.position is None else frame.position.tolist(),
            "joint_velocity_rad_s": None if frame.velocity is None else frame.velocity.tolist(),
            "tcp_xyz_m": None if frame.tcp_xyz_m is None else frame.tcp_xyz_m.tolist(),
            "trained_period_s": self.trained_period_s, "preview_period_s": self.preview_period_s,
            "status": "blocked",
        }
        if frame.issues:
            return {**result, "reasons": list(frame.issues)}
        if not 0 <= frame.time_s < self.max_time_s:
            return {**result, "reasons": ["episode_time_outside_limit"]}
        low, high = self.limits
        # A joint held at its limit reads slightly past it (encoder rounding, servo overshoot).
        if np.any(frame.position < low - JOINT_LIMIT_TOL_RAD) or np.any(frame.position > high + JOINT_LIMIT_TOL_RAD):
            return {**result, "reasons": ["measured_joint_outside_limits"]}

        prior = frame.last_target
        prior_source = "recorded_applied_target"
        if prior is None:
            if not self.assume_stationary_hold or np.max(np.abs(frame.velocity)) > STATIONARY_MAX_RAD_S:
                return {**result, "reasons": ["last_applied_target_unavailable"]}
            if self.hold_reference is None:
                self.hold_reference = frame.position.copy()
            if np.max(np.abs(frame.position - self.hold_reference)) > STATIONARY_DRIFT_RAD:
                return {**result, "reasons": ["stationary_hold_assumption_broken"]}
            prior, prior_source = self.hold_reference, "assumed_stationary_hold"
        if np.any(prior < low) or np.any(prior > high):
            return {**result, "reasons": ["previous_target_outside_joint_limits"]}
        result.update(
            previous_target_source=prior_source, previous_target_rad=prior.tolist(),
            previous_target_stamp_ns=frame.last_target_stamp_ns,
        )

        qx, qy, qz, qw = frame.quaternion_xyzw / np.linalg.norm(frame.quaternion_xyzw)
        approach = np.array([1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + qw * qz), 2 * (qx * qz - qw * qy)])
        expected_xyz, expected_approach, _ = tcp_kinematics(frame.position)
        fk_error = float(np.linalg.norm(frame.tcp_xyz_m - expected_xyz))
        result["fk_position_error_m"] = fk_error
        if fk_error > FK_POSITION_TOLERANCE_M or approach @ expected_approach < math.cos(FK_AXIS_TOLERANCE_RAD):
            return {**result, "reasons": ["recorded_tcp_and_joint_fk_disagree"]}
        if not tcp_in_workspace(frame.tcp_xyz_m, self.workspace, check_min_z=not action_only):
            return {**result, "reasons": ["tcp_outside_workspace"]}

        self.vision.update(frame)
        obs = self.observation.build(
            time_s=frame.time_s, q=frame.position, qvel=frame.velocity, command=prior,
            tcp_xyz=frame.tcp_xyz_m, approach_axis=approach, detector=self.vision,
        )
        result.update(observation=obs.tolist(), vision_valid=bool(obs[30]))
        start = time.perf_counter()
        try:
            action = self.policy.predict(obs)
            action = normalized_vector(action, ACTION_SIZE, "Action")
        except (TypeError, ValueError) as exc:
            return {**result, "reasons": ["invalid_policy_action"], "error": str(exc),
                    "inference_ms": (time.perf_counter() - start) * 1000}
        except RuntimeError as exc:
            return {**result, "reasons": ["policy_inference_error"], "error": str(exc),
                    "inference_ms": (time.perf_counter() - start) * 1000}
        after_inference = time.perf_counter()
        result.update(action=action.tolist(), inference_ms=(after_inference - start) * 1000)
        if action_only:
            result["status"] = "action"
            return result
        try:
            candidate = preview_target(action, frame.tcp_xyz_m, prior, self.limits, self.config, self.preview_period_s)
        except np.linalg.LinAlgError as exc:
            return {**result, "reasons": ["ik_solver_error"], "error": str(exc),
                    "ik_ms": (time.perf_counter() - after_inference) * 1000}
        ik_ms = (time.perf_counter() - after_inference) * 1000
        result.update(
            status="candidate" if candidate.targets_rad is not None else "blocked",
            reasons=[candidate.reason] if candidate.reason else [],
            requested_tcp_xyz_m=candidate.requested_tcp_xyz_m.tolist(),
            solved_tcp_xyz_m=None if candidate.solved_tcp_xyz_m is None else candidate.solved_tcp_xyz_m.tolist(),
            joint_target_rad=None if candidate.targets_rad is None else dict(zip(JOINT_NAMES, candidate.targets_rad.tolist())),
            ik_residual_m=candidate.residual_m, motion_scale=candidate.motion_scale,
            ik_ms=ik_ms,
        )
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--feedback", type=Path, help="Recorder JSONL, defaults to stdin")
    parser.add_argument("--vision", type=Path, help="B's cube JSONL on the same ROS clock")
    parser.add_argument("--preview-period", type=float, default=0.05, help="Candidate rate bound in seconds")
    parser.add_argument(
        "--assume-stationary-hold", action="store_true",
        help="Use a labeled stationary pose reference when applied-target feedback is unavailable",
    )
    args = parser.parse_args()
    if not math.isfinite(args.preview_period) or not 0 < args.preview_period <= 0.15:
        parser.error("--preview-period must be in (0, 0.15] seconds")
    try:
        vision = []
        if args.vision:
            with args.vision.open(encoding="utf-8") as stream:
                vision = list(read_jsonl(stream))
        runner = RobotDryRun(
            args.run_dir, period_s=args.preview_period, vision_records=vision,
            assume_stationary_hold=args.assume_stationary_hold,
        )
        if args.feedback:
            with args.feedback.open(encoding="utf-8") as stream:
                frames = list(aligned_feedback(read_jsonl(stream)))
        else:
            frames = list(aligned_feedback(read_jsonl(sys.stdin)))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    if not frames:
        parser.error("No joint feedback records")
    candidates = 0
    for frame in frames:
        result = runner.preview(frame)
        print(json.dumps(result, allow_nan=False))
        candidates += result["status"] == "candidate"
    return 0 if candidates else 2


if __name__ == "__main__":
    sys.exit(main())
