"""Replay a stored actor at the fixed development spawn and log pregrasp failures."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .diagnose_grasp import write_csv
from .diagnostics import JawGapGauge
from .env import CAMERAS
from .grasp_measurement import measure
from .inference import SACInference
from .pipeline import control_digest, load_config, make_environment, write_json


def replay(env, policy, geometry, folder, *, seed, video=False):
    raw = env.unwrapped
    obs, info = env.reset(seed=seed)
    initial = np.array(info["initial_spawn"][:2])
    gauge = JawGapGauge(raw.robot)
    rows, prefixes = [], {}
    t = 0
    with ExitStack() as stack:
        if video:
            writer = cv2.VideoWriter(str(folder / "central.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 240))
            stack.callback(writer.release)
            if not writer.isOpened():
                raise RuntimeError("Could not open MP4 writer")
        for step in range(1, 1 + round(raw.max_physics_time_s / raw.control_period_s)):
            action = policy.predict(obs)
            obs, _, terminated, truncated, info = env.step(action)
            m = measure(raw, initial, geometry, info)
            t = info["physics_time_s"]
            placement = info["placement"]
            rejected = bool(info["commands_rejected"])
            prefixes["ik_rejected"] = (prefixes.get("ik_rejected", 0) + 1) if rejected else 0
            row = {
                "time_s": t, "pregrasp_distance_m": m.pregrasp_distance, "grasp_distance_m": m.grasp_distance,
                "tilt_deg": np.rad2deg(m.tilt), "yaw_error_deg": np.rad2deg(m.yaw_error),
                "gripper_actual_rad": m.opening, "jaw_gap_mm": 1e3 * gauge.measure()[1],
                "gripper_target_rad": info["command"]["targets_rad"][-1],
                "wrist_flex_rad": info["robot_qpos_rad"][3], "wrist_roll_rad": info["robot_qpos_rad"][4],
                "cube_clearance_m": m.clearance, "cube_shift_m": m.cube_shift,
                "ik_rejected": rejected, "ik_reject_streak": prefixes["ik_rejected"],
                "ik_residual_m": info["command"]["ik_residual_m"], "motion_scale": info["command"]["motion_scale"],
                "interference": repr(info["interference"]), "collision": bool(info["interference"]),
                "robot_cube_contact": placement["robot_contact"], "bilateral": m.bilateral,
                "fixed_force_n": placement["fixed_n"], "moving_force_n": placement["moving_n"],
                "floor_force_n": placement["floor_n"], "lifted": info["lifted"],
            }
            for prefix, values in (("tcp", info["tcp_xyz_m"]), ("cube", placement["cube_center_m"])):
                row.update({f"{prefix}_{axis}_m": float(value) for axis, value in zip("xyz", values)})
            row.update({f"action_{index}": float(value) for index, value in enumerate(action)})
            rows.append(row)
            if video and (step - 1) % max(1, round(0.1 / raw.control_period_s)) == 0:
                images = [cv2.resize(raw.render_camera(name), (320, 240), interpolation=cv2.INTER_AREA) for name in CAMERAS]
                image = cv2.cvtColor(np.hstack(images), cv2.COLOR_RGB2BGR)
                status = f"{t:05.2f}s  pregrasp {1e3*m.pregrasp_distance:.0f}mm  IK {'X' if rejected else 'OK'}"
                cv2.putText(image, status, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 1, cv2.LINE_AA)
                writer.write(image)
            if terminated or truncated:
                break
    write_csv(folder / "trajectory.csv", rows)
    actions = np.array([[row[f"action_{i}"] for i in range(6)] for row in rows])
    nearest = min(rows, key=lambda row: row["pregrasp_distance_m"])
    within = [row for row in rows if row["pregrasp_distance_m"] <= geometry["approach_tolerance_m"]]
    aligned = [
        row for row in within if row["tilt_deg"] <= geometry["tilt_tolerance_deg"]
        and row["yaw_error_deg"] <= geometry["yaw_tolerance_deg"] and not row["collision"]
    ]
    count = len(rows)
    report = {
        "episodes": 1, "seed": seed, "physics_time_s": t, "steps": count, "success": bool(info["is_success"]),
        "closest_pregrasp_m": nearest["pregrasp_distance_m"], "tilt_at_closest_deg": nearest["tilt_deg"],
        "yaw_at_closest_deg": nearest["yaw_error_deg"], "opening_at_closest_rad": nearest["gripper_actual_rad"],
        "closest_grasp_m": min(row["grasp_distance_m"] for row in rows),
        "maximum_cube_shift_m": max(row["cube_shift_m"] for row in rows),
        "gripper_range_rad": [min(row["gripper_actual_rad"] for row in rows), max(row["gripper_actual_rad"] for row in rows)],
        "approach_steps": len(within), "aligned_clean_steps": len(aligned),
        "open_aligned_steps": sum(row["gripper_actual_rad"] >= geometry["open_min_rad"] for row in aligned),
        "bilateral_steps": sum(row["bilateral"] for row in rows),
        "ik_rejection_rate": sum(row["ik_rejected"] for row in rows) / count,
        "max_consecutive_ik_rejections": max(row["ik_reject_streak"] for row in rows),
        "collision_rate": sum(row["collision"] for row in rows) / count,
        "robot_cube_contact_rate": sum(row["robot_cube_contact"] for row in rows) / count,
        "action_abs_ge_0_95_rate": np.mean(np.abs(actions) >= 0.95, axis=0).tolist(),
    }
    write_json(folder / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--geometry", type=Path, default=Path("grasp_curriculum.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=22000)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    geometry = load_config(args.geometry)["geometry"]
    run = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))
    profile = args.run_dir / "policy_control.yaml"
    torch.set_num_threads(1)
    policy = SACInference(args.policy or args.run_dir / "policy_best.zip")
    policy.verify_control_profile(control_digest(profile))
    args.out.mkdir(parents=True, exist_ok=False)
    with make_environment(spawn_mode="fixed", fixed_spawn=run["fixed_spawn"], reward_mode="basic",
                          policy_config_path=profile, render_mode="rgb_array" if args.video else None) as env:
        print(json.dumps(replay(env, policy, geometry, args.out, seed=args.seed, video=args.video)), flush=True)


if __name__ == "__main__":
    main()
