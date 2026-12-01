"""Run scripted empty-jaw and physical lift diagnostics on the desktop model."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .diagnostics import DiagnosticControl, JawGapGauge
from .env import CAMERAS, ROBOT_JOINTS, PickPlaceEnv


SAMPLE_S = 0.02
FORCE_THRESHOLD_N = 0.02
MIN_CLEARANCE_M = 0.010
HOLD_S = 1.0
MAX_HOLD_SLIP_M = 0.003


@dataclass(frozen=True)
class Trial:
    name: str
    spawn: tuple[float, float, float]
    roll: float
    flex_above: float
    flex_grasp: float
    flex_lift: float
    grasp_offset_m: float = 0.014
    close_rad: float = 0.075


TRIALS = (
    Trial("central", (0.285, 0.0, 0.0), 0.047, 1.55, 1.313, 1.618),
    Trial("left_pos15", (0.275, 0.018, np.pi / 12), 0.238, 1.471, 1.244, 1.551),
    Trial("right_neg15", (0.295, -0.018, -np.pi / 12), -0.149, 1.605, 1.351, 1.658),
    Trial("far_pos30", (0.321, 0.040, np.pi / 6), 0.438, 1.658, 1.658, 1.658),
)
OVER_CLOSED_TRIAL = Trial(
    "over_closed", TRIALS[0].spawn, 0.047, 1.55, 1.313, 1.618,
    grasp_offset_m=0.011, close_rad=-0.08,
)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def save_views(env, folder, label):
    if env.render_mode != "rgb_array":
        return
    import cv2

    for camera in CAMERAS:
        bgr = cv2.cvtColor(env.render_camera(camera), cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".png", bgr)
        if not ok:
            raise RuntimeError(f"Could not encode {label} {camera}")
        (folder / f"{label}-{camera}.png").write_bytes(encoded.tobytes())


def sweep_gripper(control, folder):
    model, env = control.model, control.env
    env.reset(options={"diagnostic_spawn": TRIALS[0].spawn})
    control.set_gripper(0.10)
    control.advance(0.60)
    gauge = JawGapGauge(control)
    low, high = model.actuator("gripper").ctrlrange
    angles = (low, -0.10, 0.0, 0.075, 0.10, 0.20, 0.25, 0.50, 1.0, high)
    rows = []
    for angle in angles:
        control.set_gripper(angle)
        interference = set()
        for _ in range(300):
            control.advance(model.opt.timestep)
            interference.update(control.contacts()["interference"])
        command, actual = control.gripper_state()
        distance, projected = gauge.measure()
        rows.append({
            "command_rad": command, "actual_rad": actual, "error_rad": actual - command,
            "pad_distance_m": distance, "pad_projected_gap_m": projected,
            "fixed_pad_geom": gauge.geom_names["fixed"], "moving_pad_geom": gauge.geom_names["moving"],
            "interference": sorted(interference),
        })
        if angle == low:
            save_views(env, folder, "gripper-closed-limit")
        elif angle == high:
            save_views(env, folder, "gripper-open-limit")
        elif angle == 0.25:
            save_views(env, folder, "gripper-working-open")
    write_csv(folder / "gripper_sweep.csv", rows)
    print(f"Sweep: {len(rows)} angles; contact pads {gauge.geom_names}")
    return rows


def run_lift(control, trial, folder, video=None, *, seed=None, should_stop=None):
    env, model, data = control.env, control.model, control.data
    options = {"diagnostic_spawn": trial.spawn} if seed is None else None
    initial, _ = env.reset(seed=seed, options=options)
    actuators = [model.actuator(name).id for name in ROBOT_JOINTS[:5]]
    samples = []
    interference = set()
    target = control.eef_position()
    ik_error = 0.0
    ik_accepted = True

    def sample(phase):
        force = control.contacts()
        interference.update(force["interference"])
        eef = control.eef_position()
        position, bottom = control.cube_geometry()
        rotation = control.eef_rotation()
        cube_relative = rotation.T @ (position - eef)
        command, actual = control.gripper_state()
        row = {
            "phase": phase, "time_s": float(data.time), "ik_accepted": ik_accepted,
            "ik_error_m": ik_error, "eef_goal_error_m": float(np.linalg.norm(eef - target)),
            "eef_tilt_from_down_rad": float(np.arccos(np.clip(-rotation[2, 0], -1, 1))),
            "pinch_direction_rad": float(np.arctan2(rotation[1, 2], rotation[0, 2])),
            "gripper_command_rad": command, "gripper_actual_rad": actual,
            "wrist_flex_command_rad": float(data.actuator("wrist_flex").ctrl[0]),
            "wrist_roll_command_rad": float(data.actuator("wrist_roll").ctrl[0]),
            "wrist_flex_actual_rad": float(data.joint("wrist_flex").qpos[0]),
            "wrist_roll_actual_rad": float(data.joint("wrist_roll").qpos[0]),
            "cube_lowest_z_m": bottom, "cube_clearance_m": bottom - env.surface_z_m,
            "fixed_contact": force["fixed_n"] >= FORCE_THRESHOLD_N,
            "moving_contact": force["moving_n"] >= FORCE_THRESHOLD_N,
            "floor_contact": force["floor_n"] >= FORCE_THRESHOLD_N,
            "fixed_force_n": force["fixed_n"], "moving_force_n": force["moving_n"],
            "floor_force_n": force["floor_n"],
            "fixed_geoms": sorted(force["fixed_geoms"]), "moving_geoms": sorted(force["moving_geoms"]),
            "interference": sorted(force["interference"]),
        }
        for prefix, values in (("target", target), ("eef", eef), ("cube", position), ("cube_relative", cube_relative)):
            row.update({f"{prefix}_{axis}_m": float(value) for axis, value in zip("xyz", values)})
        samples.append(row)
        if video is not None and len(samples) % 2 == 0:
            import cv2

            frame = cv2.cvtColor(np.hstack([env.render_camera(name) for name in CAMERAS]), cv2.COLOR_RGB2BGR)
            line = f"{phase}  {data.time:5.2f} s  clearance {1000 * row['cube_clearance_m']:+.1f} mm"
            cv2.putText(frame, line, (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            video.write(frame)
        return row

    def run_for(phase, seconds):
        for _ in range(round(seconds / SAMPLE_S)):
            control.advance(SAMPLE_S)
            sample(phase)
            if should_stop is not None and should_stop():
                return False
        return True

    def move(phase, xyz, wrist, seconds, seed=None):
        nonlocal target, ik_error, ik_accepted
        target = xyz
        joints, ik_error, _ = control.solve_position_ik(xyz, wrist, arm_seed=seed)
        ik_accepted = ik_error <= 0.001
        if not ik_accepted:
            sample(phase)
            return False
        first = data.ctrl[actuators].copy()
        command = np.r_[joints, wrist]
        count = round(seconds / SAMPLE_S)
        for tick in range(1, count + 1):
            t = tick / count
            blend = t * t * (3 - 2 * t)
            data.ctrl[actuators] = first + (command - first) * blend
            control.advance(SAMPLE_S)
            sample(phase)
            if should_stop is not None and should_stop():
                return False
        return run_for(phase, 0.40) and not interference

    def finish(reason):
        hold = [row for row in samples if row["phase"] == "hold"]
        initial_hold = [row for row in samples if row["phase"] == "hold_start"]
        window = initial_hold + hold
        vectors = np.array([[row[f"cube_relative_{axis}_m"] for axis in "xyz"] for row in window])
        supported_by_jaws = [
            row["cube_clearance_m"] >= MIN_CLEARANCE_M
            and not row["floor_contact"] and row["fixed_contact"] and row["moving_contact"]
            for row in window
        ]
        slip = None
        if supported_by_jaws and supported_by_jaws[0]:
            slip = float(np.max(np.linalg.norm(vectors - vectors[0], axis=1)))
        consecutive = longest = 0
        for valid in supported_by_jaws:
            consecutive = consecutive + 1 if valid else 0
            longest = max(longest, consecutive)
        min_clearance = min((row["cube_clearance_m"] for row in window), default=None)
        if not reason and any(row["floor_contact"] or row["cube_clearance_m"] < MIN_CLEARANCE_M for row in window):
            reason = "insufficient_lift_or_drop"
        if not reason and any(not (row["fixed_contact"] and row["moving_contact"]) for row in window):
            reason = "contact_lost_during_hold"
        if not reason and slip is not None and slip > MAX_HOLD_SLIP_M:
            reason = "excess_hold_slip"
        if not reason and interference:
            reason = "interference"
        result = {
            "trial": trial.name, "initial_x_m": initial[0], "initial_y_m": initial[1],
            "initial_z_m": initial[2], "initial_yaw_rad": initial[3],
            "lift_pass": not reason, "reason": reason or "diagnostic_lift_held",
            "both_jaws_sampled": any(row["fixed_contact"] and row["moving_contact"] for row in samples),
            "max_clearance_m": max(row["cube_clearance_m"] for row in samples),
            "hold_min_clearance_m": min_clearance,
            "hold_s": max(0, longest - 1) * SAMPLE_S,
            "hold_observation_s": len(hold) * SAMPLE_S, "hold_max_slip_m": slip,
            "interference": sorted(interference),
        }
        if reason:
            save_views(env, folder, f"{trial.name}-failure")
        write_csv(folder / f"{trial.name}-trace.csv", samples)
        print(result, flush=True)
        return result

    sample("ready")
    control.set_gripper(0.25)
    if not run_for("open", 0.40):
        return finish("diagnostic_stopped")
    x, y, yaw = trial.spawn
    xy = np.array([x, y]) - trial.grasp_offset_m * np.array([np.cos(yaw), np.sin(yaw)])
    yaw_seed = float(np.arctan2(xy[1], xy[0]))
    waypoints = (
        ("raise_empty", np.array([0.252, 0.0, 0.060]), (0, 0), 1.40, None),
        ("above_cube", np.r_[xy, 0.045], (trial.flex_above, trial.roll), 2.0, [yaw_seed, .52, -.49]),
        ("approach", np.r_[xy, 0.010], (trial.flex_grasp, trial.roll), 2.0, [yaw_seed, .54, -.29]),
    )
    for phase, xyz, wrist, seconds, seed in waypoints:
        if not move(phase, xyz, wrist, seconds, seed):
            return finish(f"{phase}_" + ("interference" if ik_accepted else "ik_rejected"))
    save_views(env, folder, f"{trial.name}-approach")
    control.set_gripper(trial.close_rad)
    if not run_for("close", 0.56):
        return finish("diagnostic_stopped")
    save_views(env, folder, f"{trial.name}-grasp")
    if interference:
        return finish("close_interference")
    if not all(samples[-1][key] for key in ("fixed_contact", "moving_contact")):
        return finish("no_bilateral_contact_after_close")
    if not move("lift", np.r_[xy, 0.055], (trial.flex_lift, trial.roll), 2.0, [yaw_seed, .52, -.56]):
        return finish("lift_interference" if ik_accepted else "lift_ik_rejected")
    save_views(env, folder, f"{trial.name}-lift")
    sample("hold_start")
    if not run_for("hold", HOLD_S):
        return finish("diagnostic_stopped")
    return finish("")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pick_place/grasp_diagnostics"))
    parser.add_argument("--central-only", action="store_true")
    parser.add_argument("--negative-control", action="store_true", help="replay the early over-closed trial")
    parser.add_argument("--video", action="store_true", help="save a labelled central simulation MP4")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = PickPlaceEnv(render_mode="rgb_array")
    try:
        control = DiagnosticControl(env)
        sweep_gripper(control, args.output_dir)
        if args.video:
            import cv2

            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "central.mp4"
                video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (1280, 480))
                try:
                    if not video.isOpened():
                        raise RuntimeError("Could not open the MP4 writer")
                    central = run_lift(control, TRIALS[0], args.output_dir, video)
                finally:
                    video.release()
                shutil.copyfile(path, args.output_dir / "central.mp4")
        else:
            central = run_lift(control, TRIALS[0], args.output_dir)
        results = [central]
        if central["lift_pass"] and not args.central_only:
            results.extend(run_lift(control, trial, args.output_dir) for trial in TRIALS[1:])
        if central["lift_pass"] and args.negative_control:
            results.append(run_lift(control, OVER_CLOSED_TRIAL, args.output_dir))
        write_csv(args.output_dir / "lift_summary.csv", results)
        print(f"Outputs: {args.output_dir.resolve()}")
        return 0 if central["lift_pass"] else 1
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
