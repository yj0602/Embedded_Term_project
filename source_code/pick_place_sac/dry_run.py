"""Preview one policy-driven command in MuJoCo memory without stepping or publishing."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from .env import ROBOT_JOINTS
from .inference import CONTRACT, SACInference
from .observation import CubeDetection
from .pipeline import control_digest, make_environment, write_json


def read_vector(record, key, size):
    value = np.asarray(record[key], dtype=float)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"{key} must contain {size} finite numbers")
    return value


def observation_from_feedback(env, record):
    """Build the existing observation from a single logged, calibrated robot frame."""
    ctl = env.controller
    q = read_vector(record, "joint_position_rad", 6)
    velocity = read_vector(record, "joint_velocity_rad_s", 6)
    last_target = read_vector(record, "last_applied_target_rad", 6)
    time_s = float(record["episode_time_s"])
    if not np.isfinite(time_s) or not 0 <= time_s < env.max_physics_time_s:
        raise ValueError("episode_time_s must be between reset and the task deadline")
    if np.any(q < ctl.low) or np.any(q > ctl.high) or np.any(last_target < ctl.low) or np.any(last_target > ctl.high):
        raise ValueError("Feedback joint position or last command is outside the candidate model limits")
    detection = record.get("cube_detection")
    if detection is not None:
        xy = read_vector(detection, "plane_xy_m", 2)
        yaw = float(detection["yaw_rad"])
        stamp = float(detection["captured_at_s"])
        if not np.isfinite([yaw, stamp]).all():
            raise ValueError("Detection yaw and capture time must be finite")
        detection = CubeDetection(xy, yaw, stamp)

    # Only local simulation memory is written, and no dynamics step is taken.
    env.data.qpos[ctl.qpos_index] = q
    env.data.qvel[ctl.qvel_index] = velocity
    env.data.ctrl[ctl.actuators] = last_target
    mujoco.mj_kinematics(env.model, env.data)
    env.observation.reset()

    class RecordedDetector:
        def detect(self):
            return detection

    return env.observation.build(
        time_s=time_s, q=q, qvel=velocity, command=last_target,
        tcp_xyz=env.robot.eef_position(), approach_axis=env.robot.eef_rotation()[:, 0],
        detector=RecordedDetector(),
    )


def preview_command(policy, env, obs):
    action = policy.predict(obs)
    command = env.controller.apply(action)
    return {
        "mode": "dry_run", "hardware_output": False, "contract": CONTRACT,
        "control_period_s": env.control_period_s, "physics_time_s": float(env.data.time),
        "observation": obs.tolist(), "action": action.tolist(),
        "joint_target_rad": dict(zip(ROBOT_JOINTS, command.targets_rad.tolist())),
        "requested_tcp_xyz_m": command.requested_xyz_m.tolist(),
        "solved_tcp_xyz_m": None if command.solved_xyz_m is None else command.solved_xyz_m.tolist(),
        "ik_accepted": command.accepted,
        "ik_residual_m": command.ik_residual_m if np.isfinite(command.ik_residual_m) else None,
        "motion_scale": command.motion_scale, "reason": command.reason,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--feedback", type=Path, help="JSON snapshot from a calibrated/offline robot log")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))
    policy = SACInference(args.policy or args.run_dir / "policy_final.zip")
    policy.verify_control_profile(control_digest(args.run_dir / "policy_control.yaml"))
    with make_environment(spawn_mode="fixed" if run["spawn_mode"] == "curriculum" else run["spawn_mode"],
                          fixed_spawn=run["fixed_spawn"], reward_mode=run["reward_mode"],
                          policy_config_path=args.run_dir / "policy_control.yaml") as env:
        obs, _ = env.reset(seed=run["evaluation"]["seed"])
        raw = env.unwrapped
        if args.feedback:
            obs = observation_from_feedback(raw, json.loads(args.feedback.read_text(encoding="utf-8")))
        result = preview_command(policy, raw, obs)
        result["feedback_source"] = "recorded_frame" if args.feedback else "simulated_reset"
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
