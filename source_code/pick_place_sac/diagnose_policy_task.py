"""Exercise the actor-facing six-action loop using a separate diagnostic reference."""

import argparse
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import mujoco
import numpy as np

from .diagnose_grasp import TRIALS, save_views, write_csv
from .diagnose_place import PlaceDiagnostic
from .diagnostics import DiagnosticControl, JawGapGauge
from .env import ROBOT_JOINTS, PickPlaceEnv
from .policy_env import PolicyPickPlaceEnv
from .reward import PickPlaceReward


OUTPUT = Path("outputs/pick_place/policy_task")
LEGACY = Path("outputs/pick_place/full_diagnostics")
FAILED_SEEDS = (2, 3, 4, 5, 9)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def reference_commands(trial):
    with TemporaryDirectory() as tmp:
        env = PickPlaceEnv()
        planner = PlaceDiagnostic(env, Path(tmp))
        indices = [env.model.actuator(name).id for name in ROBOT_JOINTS]
        targets, phases = [], []
        check_tick = planner.control.on_tick

        def capture():
            targets.append(env.data.ctrl[indices].copy())
            phases.append(planner.phase)
            return check_tick()

        planner.control.on_tick = capture
        try:
            with redirect_stdout(io.StringIO()):
                result = planner.execute(trial)
            grasp = read_csv(Path(tmp) / f"{trial.name}-trace.csv")
            grasp_times = np.array([float(row["time_s"]) for row in grasp])
            for tick, phase in enumerate(phases):
                if phase == "grasp_lift":
                    index = max(0, np.searchsorted(grasp_times, (tick + 1) * env.model.opt.timestep + 1e-9) - 1)
                    phases[tick] = grasp[index]["phase"]
            return np.asarray(targets), phases, result
        finally:
            env.close()


def reference_action(env, pose, target):
    """Express one scripted joint target as six normalized actions and its TCP position."""
    ctl = env.controller
    pose.qpos[ctl.qpos_index] = target
    mujoco.mj_kinematics(env.model, pose)
    xyz = env._world_to_base(pose.site_xpos[env.robot.eef_site])
    prior = env.data.ctrl[ctl.actuators].copy()
    return np.r_[
        (xyz - env.robot.eef_position()) / ctl.xyz_scale,
        (target[4] - prior[4]) / ctl.max_step[4],
        (target[3] - prior[3]) / ctl.max_step[3],
        np.interp(target[5], ctl.gripper_range, [-1.0, 1.0]),
    ], xyz


def replay(trial, folder, *, comparison_cadence=False, images=False, reward_mode=None,
           period_s=None, policy_config_path=None):
    targets, phases, reference = reference_commands(trial)
    env = PolicyPickPlaceEnv(
        control_period_s=0.05 if comparison_cadence else period_s, reward_mode=reward_mode,
        policy_config_path=policy_config_path,
        render_mode="rgb_array" if images else None,
    )
    ctl = env.controller
    dt = env.model.opt.timestep
    pose = mujoco.MjData(env.model)
    trace = []
    max_hold_s = 0.0
    last_phase = None
    started = perf_counter()
    try:
        env.reset(options={"diagnostic_spawn": trial.spawn})
        last_tcp = env.robot.eef_position()
        for _ in range(int(np.ceil(env.max_physics_time_s / (dt * env._control_ticks)))):
            start_time = env.data.time
            tick = min(round(env.data.time / dt) + env._control_ticks - 1, len(targets) - 1)
            target = targets[tick]
            phase = phases[tick]
            if images and phase != last_phase and last_phase is not None:
                save_views(env, folder, f"{trial.name}-{last_phase}")
            last_phase = phase
            action, xyz = reference_action(env, pose, target)
            _, reward, terminated, truncated, info = env.step(np.clip(action, -1, 1).astype(np.float32))
            max_hold_s = max(max_hold_s, info["held_s"])
            placement = info["placement"]
            row = {
                "phase": phase, "time_s": env.data.time, "reward": reward,
                "ik_accepted": info["command"]["accepted"], "ik_residual_m": info["command"]["ik_residual_m"],
                "tcp_reference_error_m": np.linalg.norm(info["tcp_xyz_m"] - xyz),
                "tcp_sample_speed_m_s": np.linalg.norm(info["tcp_xyz_m"] - last_tcp) / (env.data.time - start_time),
                "joint_target_error_rad": np.linalg.norm(info["command"]["targets_rad"] - target),
                "joint_tracking_error_rad": np.sqrt(np.mean((info["command"]["targets_rad"] - info["robot_qpos_rad"]) ** 2)),
                "contact_loss_events": info["contact_loss_events"],
                "loaded_physics_ticks": info["loaded_physics_ticks"],
                "action_clipped": bool(np.any(np.abs(action) > 1)),
                "gripper_cmd_rad": info["command"]["targets_rad"][-1],
                "gripper_actual_rad": info["robot_qpos_rad"][-1],
                "wrist_flex_rad": info["robot_qpos_rad"][3], "wrist_roll_rad": info["robot_qpos_rad"][4],
                "fixed_force_n": placement["fixed_n"], "moving_force_n": placement["moving_n"],
                "floor_force_n": placement["floor_n"], "cube_clearance_m": placement["cube_lowest_m"] - env.surface_z_m,
                "robot_cube_contact": placement["robot_contact"],
                "interference": "|".join("/".join(pair) for pair in info["interference"]),
                **{key: info[key] for key in ("grasped", "lifted", "carried", "placed", "held_s", "is_success", "end_reason")},
                "inside": placement["inside"],
            }
            for prefix, values in (("tcp", info["tcp_xyz_m"]), ("cube", placement["cube_center_m"]),
                                   ("cube_relative_tcp", placement["cube_relative_tcp_m"])):
                row.update({f"{prefix}_{axis}_m": float(value) for axis, value in zip("xyz", values)})
            row.update({f"reward_{key}": value for key, value in info["reward_terms"].items()})
            row.update({f"action_{index}": value for index, value in enumerate(np.clip(action, -1, 1))})
            trace.append(row)
            last_tcp = info["tcp_xyz_m"]
            if terminated or truncated:
                break
        if images:
            save_views(env, folder, f"{trial.name}-final")
        write_csv(folder / f"{trial.name}-actions.csv", trace)
        wall = perf_counter() - started
        return {
            "trial": trial.name, "reference_success": reference["success"], "control_period_s": dt * env._control_ticks,
            "time_s": env.data.time, "success": info["is_success"], "reason": info["end_reason"], "max_hold_s": max_hold_s,
            "reward_mode": info["reward_mode"], "episode_reward": sum(row["reward"] for row in trace),
            **{key: info[key] for key in ("grasped", "lifted", "carried", "placed")},
            "inside": info["placement"]["inside"], "robot_cube_contact": info["placement"]["robot_contact"],
            "floor_force_n": info["placement"]["floor_n"], "actual_open_rad": info["robot_qpos_rad"][-1],
            "ik_rejected_steps": sum(not row["ik_accepted"] for row in trace),
            "max_tcp_reference_error_m": max(row["tcp_reference_error_m"] for row in trace),
            "interference_steps": sum(bool(row["interference"]) for row in trace),
            "steps": len(trace), "wall_seconds": wall, "physics_timestep_s": dt,
            "environment_steps_per_wall_s": len(trace) / wall,
            "simulated_s_per_wall_s": env.data.time / wall,
            "ik_success_rate": np.mean([row["ik_accepted"] for row in trace]),
            "joint_tracking_rmse_rad": np.sqrt(np.mean([row["joint_tracking_error_rad"] ** 2 for row in trace])),
            "contact_loss_events": sum(row["contact_loss_events"] for row in trace),
            "loaded_physics_ticks": sum(row["loaded_physics_ticks"] for row in trace),
            "max_sample_tcp_speed_m_s": max(row["tcp_sample_speed_m_s"] for row in trace),
        }
    finally:
        env.close()


def analyze_legacy_slip(folder, source):
    """Derive relative TCP motion and speed from actual historical MuJoCo samples."""
    env = PickPlaceEnv()
    try:
        control = DiagnosticControl(env)
        env.reset(options={"diagnostic_spawn": TRIALS[0].spawn})
        control.set_gripper(0.10)
        control.advance(0.60)
        gauge = JawGapGauge(control)
        pose = env.data
        indices = [env.model.jnt_qposadr[env.model.joint(name).id] for name in ROBOT_JOINTS]
        site = env.model.site("gripperframe").id
        trace, summary = [], []
        for seed in FAILED_SEEDS:
            rows = [r for r in read_csv(source / f"seed-{seed}-placement.csv") if r["phase"] == "carry"]
            first_relative = previous_q = previous_time = previous_eef = None
            samples = []
            for row in rows:
                joint_angles = [float(row[f"{name}_rad"]) for name in ROBOT_JOINTS]
                pose.qpos[indices] = joint_angles
                mujoco.mj_kinematics(env.model, pose)
                rotation = env._base_rotation().T @ pose.site_xmat[site].reshape(3, 3)
                eef = np.array([float(row[f"eef_{axis}_m"]) for axis in "xyz"])
                cube = np.array([float(row[f"cube_{axis}_m"]) for axis in "xyz"])
                relative = rotation.T @ (cube - eef)
                first_relative = relative if first_relative is None else first_relative
                now = float(row["time_s"])
                speed = None if previous_time is None or now <= previous_time else np.linalg.norm(eef - previous_eef) / (now - previous_time)
                q = float(row["gripper_actual_rad"])
                sample = {
                    "seed": seed, "time_s": now, "tcp_sample_speed_m_s": speed,
                    "tcp_tilt_from_down_deg": np.rad2deg(np.arccos(np.clip(-rotation[2, 0], -1, 1))),
                    "actual_gripper_delta_from_previous_rad": None if previous_q is None else q - previous_q,
                    "jaw_projected_gap_m": gauge.measure()[1],
                    "relative_tcp_change_m": np.linalg.norm(relative - first_relative),
                    "relative_tcp_x_m": relative[0], "relative_tcp_y_m": relative[1], "relative_tcp_z_m": relative[2],
                    **{key: float(row[key]) for key in (
                        "gripper_cmd_rad", "gripper_actual_rad", "fixed_force_n", "moving_force_n", "floor_force_n",
                        "wrist_flex_rad", "wrist_roll_rad", "cube_clearance_m", "ik_error_m", "min_arm_margin_rad",
                    )},
                    "reason": row["reason"],
                }
                samples.append(sample)
                previous_q, previous_time, previous_eef = q, now, eef
            trace.extend(samples)
            onset = next((s for s in samples if s["relative_tcp_change_m"] >= 0.002), None)
            summary.append({
                **samples[-1], "carry_start_s": samples[0]["time_s"],
                "first_2mm_tcp_shift_s": None if onset is None else onset["time_s"],
                "first_2mm_tcp_shift_speed_m_s": None if onset is None else onset["tcp_sample_speed_m_s"],
                "max_sampled_tcp_speed_m_s": max(s["tcp_sample_speed_m_s"] or 0.0 for s in samples),
                "carry_start_jaw_gap_m": samples[0]["jaw_projected_gap_m"],
            })
        write_csv(folder / "legacy-slip-trace.csv", trace)
        write_csv(folder / "legacy-slip-summary.csv", summary)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--legacy-dir", type=Path, default=LEGACY)
    parser.add_argument("--compare-50ms", action="store_true", help="use the previous 50 ms policy step")
    parser.add_argument("--reward-mode", choices=PickPlaceReward.MODES)
    parser.add_argument("--images", action="store_true")
    parser.add_argument("--legacy-only", action="store_true", help="analyze existing carry traces without replay")
    parser.add_argument("--extra-trials", action="store_true", help="also execute the three rotated reference spawns")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if all((args.legacy_dir / f"seed-{seed}-placement.csv").exists() for seed in FAILED_SEEDS):
        analyze_legacy_slip(args.output_dir, args.legacy_dir)
    else:
        print(f"Legacy carry analysis requires all five seed traces in {args.legacy_dir}", flush=True)
        if args.legacy_only:
            return 2
    if args.legacy_only:
        return 0
    results = []
    for trial in TRIALS if args.extra_trials else TRIALS[:1]:
        result = replay(trial, args.output_dir, comparison_cadence=args.compare_50ms, images=args.images,
                        reward_mode=args.reward_mode)
        results.append(result)
        print(result, flush=True)
    write_csv(args.output_dir / "summary.csv", results)
    return 0 if results[0]["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
