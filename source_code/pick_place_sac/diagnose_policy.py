"""Compare the two continuous controllers without training or privileged control."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .diagnose_grasp import FORCE_THRESHOLD_N, write_csv
from .policy_env import PolicyPickPlaceEnv


def grip_action(env, radians):
    return float(np.interp(radians, env.controller.gripper_range, [-1, 1]))


def axis_probes(env, dim):
    labels = ["x", "y", "z", "roll", "flex", "gripper"] if dim == 6 else ["x", "y", "z", "roll", "gripper"]
    rows = []
    for axis, label in enumerate(labels):
        for direction in (-1, 1):
            env.reset(seed=0)
            initial = np.r_[env.robot.eef_position(), env.controller.joint_positions()[[4, 3, 5]]]
            action = np.zeros(dim, dtype=np.float32)
            action[-1] = grip_action(env, 0.2)
            cadence_ratio = min(1.0, env.control_period_s / 0.05)
            action[axis] = 0.55 * cadence_ratio * direction if label != "gripper" else direction
            rejects = 0
            interference = set()
            for _ in range(max(1, round(0.30 / env.control_period_s))):
                _, _, _, _, info = env.step(action)
                rejects += not info["command"]["accepted"]
                interference.update(info["interference"])
            change = np.r_[info["tcp_xyz_m"], info["robot_qpos_rad"][[4, 3, 5]]] - initial
            component = change[["x", "y", "z", "roll", "flex", "gripper"].index(label)]
            rows.append({
                "action_dim": dim, "axis": label, "direction": direction,
                "observed_delta": component, "direction_matches": direction * component > 1e-4,
                "tcp_dx_m": change[0], "tcp_dy_m": change[1], "tcp_dz_m": change[2],
                "roll_delta_rad": change[3], "flex_delta_rad": change[4], "gripper_delta_rad": change[5],
                "rejects": rejects, "interference": sorted(interference),
            })
    return rows


def path_points(env, x, y):
    # Reference geometry for the offline probe only. No waypoint reaches the action controller.
    grasp_x = x - 0.014
    roll = 0.047 - 1.3 * np.arctan2(y, grasp_x)
    return (
        ("raise_empty", [0.252, 0, 0.060], 0, 0.0),
        ("approach", [grasp_x, y, 0.045], roll, None),
        ("grasp", [grasp_x, y, 0.010], roll, None),
        ("lift", [grasp_x, y, 0.055], roll, None),
        ("carry", [0.350, y / 2, 0.056], roll / 2 + 0.0235, 1.48),
        ("goal_center_above", [*env.target_center_xy_m, 0.055], 0.047, 1.23),
        ("setdown_above", [0.373, 0.0, 0.055], 0.047, 1.33),
        ("lower", [0.373, 0.0, 0.009], 0.047, 1.23),
    )


def point_probes(env, points, case, dim):
    rows, targets = [], []
    current = env.controller.joint_positions()
    continuity = current.copy()
    for name, xyz, roll, reference in points:
        radial = np.arctan2(xyz[1], xyz[0])
        seeds = (
            continuity,
            np.r_[radial, -.7, 1.4, current[3:]],
            np.r_[radial, .6, -.5, current[3:]],
            np.r_[radial, 1.1, -1.3, current[3:]],
        )
        # Flexible points use the same geometric reference when evaluating both modes.
        angles = [reference] if reference is not None else np.linspace(0.55, env.controller.high[3], 32)
        min_residual = float("inf")
        best = None
        for seed in seeds:
            if dim == 5 and reference is not None:
                candidates = [None]
            else:
                candidates = angles
            for flex in candidates:
                pose, residual, rotation = env.controller.solve_pose(xyz, roll, flex, prior=seed, limit_step=False)
                min_residual = min(min_residual, residual)
                if pose is None:
                    continue
                tilt = np.rad2deg(np.arccos(np.clip(-rotation[2, 0], -1, 1)))
                preferred = env.controller.flex["preferred_tilt_from_down_deg"]
                score = abs(tilt - preferred) if reference is None or dim == 5 else residual
                if best is None or score < best[0]:
                    best = (score, pose, residual, tilt)
        if best:
            _, pose, residual, tilt = best
            continuity = np.r_[pose, current[-1]]
            flex = pose[3]
        else:
            flex, residual, tilt = reference, min_residual, None
        rows.append({
            "case": case, "action_dim": dim, "phase": name, "target_x_m": xyz[0], "target_y_m": xyz[1],
            "target_z_m": xyz[2], "roll_rad": roll, "flex_rad": flex, "ik_reachable": best is not None,
            "ik_residual_m": residual, "tilt_from_down_deg": tilt,
        })
        targets.append((name, np.asarray(xyz), roll, flex))
    return rows, targets


def continuous_path(env, points, case, dim, path_kind):
    stats, samples = [], []
    previous = env.controller.joint_positions()
    stopped = False
    for name, xyz, roll, flex in points:
        max_residual, max_joint_delta, rejects = 0.0, 0.0, 0
        interference = set()
        margin = float("inf")
        reached = False
        end_reason = "not_run_after_collision_or_timeout" if stopped else "waypoint_not_reached"
        error = None
        step_count = 0
        if dim == 6 and flex is None and not stopped:
            end_reason = "point_ik_unreachable"
        elif not stopped:
            for step_count in range(1, round(2.6 / env.control_period_s) + 1):
                cmd_now = env.data.ctrl[env.controller.actuators]
                action = [
                    *(0.45 * (xyz - env.robot.eef_position()) / env.controller.xyz_scale),
                    (roll - cmd_now[4]) / env.controller.config["roll_step_rad"],
                ]
                if dim == 6:
                    # Flex arrives over several steps instead of changing first at the start of a segment.
                    action.append((flex - cmd_now[3]) / (3 * env.controller.config["flex_step_rad"]))
                action.append(grip_action(env, 0.25))
                # Keep this external probe well below the configured policy maxima.
                limit = 0.4 * min(1.0, env.control_period_s / 0.05)
                action[:-1] = np.clip(action[:-1], -limit, limit)
                _, _, term, trunc, info = env.step(action)
                command = info["command"]
                rejects += not command["accepted"]
                max_residual = max(max_residual, command["ik_residual_m"])
                error = float(np.linalg.norm(xyz - info["tcp_xyz_m"]))
                q = info["robot_qpos_rad"]
                max_joint_delta = max(max_joint_delta, float(np.max(np.abs(q - previous))))
                margin = min(margin, info["min_joint_margin_rad"])
                previous = q
                interference.update(info["interference"])
                if info["touched_cube"]:
                    if info["cube_jaw_geoms"]:
                        interference.update(("object_cube_geom", geom) for geom in info["cube_jaw_geoms"])
                    else:
                        interference.add(("cube", "robot"))
                samples.append({
                    "case": case, "action_dim": dim, "path_kind": path_kind,
                    "phase": name, "time_s": info["physics_time_s"],
                    "tcp_xyz_m": info["tcp_xyz_m"].tolist(), "joint_rad": q.tolist(),
                    "command_rad": command["targets_rad"].tolist(),
                    "ik_residual_m": command["ik_residual_m"], "ik_accepted": command["accepted"],
                    "endpoint_error_m": error, "joint_margin_rad": info["min_joint_margin_rad"],
                    "physics_substep_delta_rad": info["max_substep_joint_delta_rad"],
                    "interference": sorted(interference),
                })
                if interference or margin < -0.001 or term or trunc:
                    end_reason = "collision" if interference else "joint_limit" if margin < -0.001 else "episode_ended"
                    stopped = True
                    break
                if error <= 0.002 and abs(q[4] - roll) <= 0.02 and (dim == 5 or abs(q[3] - flex) <= 0.025):
                    reached, end_reason = True, ""
                    break
        stats.append({
            "case": case, "action_dim": dim, "path_kind": path_kind,
            "phase": name, "reached": reached, "reason": end_reason,
            "steps": step_count, "final_error_m": error, "rejects": rejects,
            "max_ik_residual_m": max_residual if step_count else None,
            "max_actual_joint_step_rad": max_joint_delta if step_count else None,
            "min_joint_margin_rad": margin if step_count else None, "interference": sorted(interference),
        })
    return stats, samples


def analyze_seeds(folder):
    with (folder / "summary.csv").open(encoding="utf-8", newline="") as stream:
        summary = list(csv.DictReader(stream))
    result = []
    for run in summary:
        name = run["trial"]
        if not name.startswith("seed-"):
            continue
        with (folder / f"{name}-placement.csv").open(encoding="utf-8", newline="") as stream:
            trace = list(csv.DictReader(stream))
        last = trace[-1]
        reason = run["reason"]
        if run["success"] == "True":
            category = "success"
        elif "ik_" in reason:
            category = "ik_failure"
        elif "interference" in reason or "joint_limit" in reason:
            category = "collision_or_joint_limit"
        elif run["grasped"] != "True" or run["lifted"] != "True":
            category = "grasp_or_lift_failure"
        elif reason == "carry_contact_lost_or_dropped":
            below_contact = min(float(last["fixed_force_n"]), float(last["moving_force_n"])) < FORCE_THRESHOLD_N
            category = "carry_slip_contact_loss" if below_contact and float(last["cube_clearance_m"]) > 0.01 else "carry_support_or_clearance_failure"
        elif run["last_phase"] in ("release", "retreat", "hold"):
            category = "release_or_hold_failure"
        elif run["last_phase"] == "lower":
            category = "setdown_failure"
        else:
            category = "other_failure"
        result.append({
            "trial": name, "category": category, "original_reason": reason, "phase": run["last_phase"],
            "time_s": run["time_s"], "tcp_relative_slip_m": run["carry_max_slip_m"],
            "cube_clearance_at_stop_m": last["cube_clearance_m"],
            "fixed_n_at_stop": last["fixed_force_n"], "moving_n_at_stop": last["moving_force_n"],
            "floor_n_at_stop": last["floor_force_n"],
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("5", "6", "both"), default="both")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pick_place/policy_control"))
    parser.add_argument("--policy-config", type=Path)
    parser.add_argument("--legacy-dir", type=Path, default=Path("outputs/pick_place/full_diagnostics"))
    parser.add_argument("--center-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dim in (5, 6) if args.mode == "both" else (int(args.mode),):
        env = PolicyPickPlaceEnv(action_dim=dim, policy_config_path=args.policy_config)
        try:
            output = args.output_dir
            write_csv(output / f"axes-{dim}d.csv", axis_probes(env, dim))
            env.reset(seed=0)
            heights = [(f"goal_{z:.3f}", [*env.target_center_xy_m, z], 0.047, 1.23)
                       for z in (0.009, 0.025, 0.055, 0.080)]
            goal_rows, _ = point_probes(env, heights, "goal_center", dim)
            write_csv(output / f"goal-heights-{dim}d.csv", goal_rows)
            point_rows, path_rows, samples = [], [], []
            corners = [(f"x{x:.3f}_y{y:+.3f}", x, y) for x in (0.270, 0.330) for y in (-0.060, 0.060)]
            for case, x, y in [("center", 0.300, 0.0)] + ([] if args.center_only else corners):
                env.reset(options={"diagnostic_spawn": [x, y, 0.0]})
                points, targets = point_probes(env, path_points(env, x, y), case, dim)
                path, trace = continuous_path(env, targets, case, dim, "pick_to_goal")
                env.reset(options={"diagnostic_spawn": [x, y, 0.0]})
                transit_points = [p for p in targets if p[0] not in ("grasp", "lift")]
                transit, transit_trace = continuous_path(env, transit_points, case, dim, "empty_transit")
                point_rows.extend(points)
                path_rows.extend(path + transit)
                samples.extend(trace + transit_trace)
                print(f"{dim}D {case}: IK {sum(row['ik_reachable'] for row in points)}/{len(points)}, "
                      f"physical {sum(row['reached'] for row in path)}/{len(path)}, "
                      f"empty transit {sum(row['reached'] for row in transit)}/{len(transit)}", flush=True)
                if x == 0.330:
                    env.reset(options={"diagnostic_spawn": [x, y, 0.0]})
                    clearance = (targets[0], ("clearance_xy", np.array([0.296, y, 0.095]), targets[1][2], 0.95), *targets[1:])
                    alternate, alternate_trace = continuous_path(env, clearance, case, dim, "far_clearance")
                    path_rows.extend(alternate)
                    samples.extend(alternate_trace)
                    print(f"{dim}D {case} via 95 mm clearance: {sum(row['reached'] for row in alternate)}/{len(alternate)}", flush=True)
            write_csv(output / f"points-{dim}d.csv", point_rows)
            write_csv(output / f"path-{dim}d.csv", path_rows)
            if samples:
                write_csv(output / f"trace-{dim}d.csv", samples)
        finally:
            env.close()
    if (args.legacy_dir / "summary.csv").is_file():
        result = analyze_seeds(args.legacy_dir)
        if result:
            write_csv(args.output_dir / "legacy-seed-analysis.csv", result)
    else:
        print(f"Legacy results missing at {args.legacy_dir}; run diagnose_place --seeds.")


if __name__ == "__main__":
    main()
