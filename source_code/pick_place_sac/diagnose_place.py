"""Run the empty and loaded tabletop placement diagnostics."""

import argparse
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .diagnose_grasp import FORCE_THRESHOLD_N, TRIALS, Trial, run_lift, save_views, write_csv
from .diagnostics import DiagnosticControl
from .env import CAMERAS, ROBOT_JOINTS, PickPlaceEnv
from .success import PlacementTracker, bottom_face


PLACE_X = 0.373
LOWER_FLEX = 1.23
TRANSPORT_GRIP_RAD = 0.055
RELEASE_RAD = 0.55
RELEASE_TOL_RAD = 0.01
SAMPLE_S = 0.02


def carry_waypoints(y, roll):
    return (
        ([0.321, y / 2, 0.058], (1.57, (roll + 0.047) / 2)),
        ([0.350, 0.0, 0.056], (1.48, 0.047)),
        ([PLACE_X, 0.0, 0.055], (1.33, 0.047)),
    )


class PlaceDiagnostic:
    carry_grip_rad = TRANSPORT_GRIP_RAD
    carry_targets = staticmethod(carry_waypoints)

    def __init__(self, env, folder, video=None):
        self.env, self.folder, self.video = env, folder, video
        self.control = DiagnosticControl(env, on_tick=self.check_tick)
        self.data, self.model = env.data, env.model
        self.arm = [self.model.actuator(name).id for name in ROBOT_JOINTS[:5]]
        self.joints = [self.model.joint(name).id for name in ROBOT_JOINTS]
        self.qpos = self.model.jnt_qposadr[self.joints]
        self.limits = self.model.jnt_range[self.joints]
        self.rows = []
        self.phase = "prepare"
        self.goal = np.zeros(3)
        self.ik_error = 0.0
        self.tracker = None
        self.support = False
        self.bilateral = False
        self.failure = ""
        self.max_slip_m = 0.0
        self.carry_reference = None
        self.release_xy = None
        self.detach_xy = None
        self.release_settled_xy = None
        self.recontact_after_detach = False
        self.video_time = 0.0

    def check_tick(self):
        contacts = self.control.contacts()
        self.support = contacts["floor_n"] >= FORCE_THRESHOLD_N
        self.bilateral = min(contacts["fixed_n"], contacts["moving_n"]) >= FORCE_THRESHOLD_N
        q = self.data.qpos[self.qpos]
        margin = np.minimum(q - self.limits[:, 0], self.limits[:, 1] - q)
        if contacts["interference"]:
            self.failure = f"{self.phase}_interference: {sorted(contacts['interference'])}"
        elif np.min(margin) < -0.001:
            self.failure = f"{self.phase}_joint_limit"
        if self.phase == "empty" and contacts["robot_cube_contact"]:
            self.failure = "empty_path_touched_cube"

        position, lowest = self.control.cube_geometry()
        rotation = self.env._base_rotation().T @ self.data.geom_xmat[self.env._cube].reshape(3, 3)
        corners = bottom_face(position, rotation, self.model.geom_size[self.env._cube])
        clearance = lowest - self.env.surface_z_m
        eef = self.control.eef_position()
        command, actual = self.control.gripper_state()
        now = float(self.data.time)
        if self.tracker:
            self.tracker.update(
                now, position[:2], corners[:, :2], clearance,
                bilateral=self.bilateral, floor_supported=self.support,
                robot_contact=contacts["robot_cube_contact"],
                open_reached=actual >= RELEASE_RAD - RELEASE_TOL_RAD,
                upright=rotation[2, 2] >= np.cos(np.deg2rad(10)),
            )
        if self.phase == "carry" and self.carry_reference is not None:
            relative = self.control.eef_rotation().T @ (position - eef)
            self.max_slip_m = max(self.max_slip_m, float(np.linalg.norm(relative - self.carry_reference)))
            if not self.bilateral or self.support or clearance < 0.010:
                self.failure = "carry_contact_lost_or_dropped"
        if self.phase == "lower" and not self.bilateral and not self.support and clearance > 0.002:
            self.failure = "lower_lost_grip_above_board"
        if self.phase == "release" and self.detach_xy is None and not contacts["robot_cube_contact"]:
            self.detach_xy = position[:2].copy()
        elif self.detach_xy is not None and contacts["robot_cube_contact"]:
            self.recontact_after_detach = True
        if (
            not self.rows or now - self.rows[-1]["time_s"] >= SAMPLE_S - 1e-9
            or self.rows[-1]["phase"] != self.phase or self.failure or self.finished
        ):
            row = {
                "phase": self.phase, "time_s": now, "ik_error_m": self.ik_error,
                "eef_goal_error_m": float(np.linalg.norm(self.goal - eef)),
                "fixed_force_n": contacts["fixed_n"], "moving_force_n": contacts["moving_n"],
                "floor_force_n": contacts["floor_n"], "robot_cube_contact": contacts["robot_cube_contact"],
                "cube_lowest_m": lowest, "cube_clearance_m": clearance,
                "gripper_cmd_rad": command, "gripper_actual_rad": actual,
                "wrist_flex_rad": q[3], "wrist_roll_rad": q[4], "min_arm_margin_rad": min(margin[:5]),
                "inside": self.tracker.inside if self.tracker else None,
                "held_s": self.tracker.held_s if self.tracker else 0.0,
                "reason": self.failure,
            }
            for prefix, values in (("goal", self.goal), ("eef", eef), ("cube", position)):
                row.update({f"{prefix}_{axis}_m": float(value) for axis, value in zip("xyz", values)})
            for joint, position_rad, limit_margin_rad in zip(ROBOT_JOINTS, q, margin):
                row[f"{joint}_rad"] = float(position_rad)
                row[f"{joint}_limit_margin_rad"] = float(limit_margin_rad)
            row["footprint_margin_m"] = float(
                self.env.target_side_length_m / 2 - np.max(np.abs(corners[:, :2] - self.env.target_center_xy_m))
            )
            self.rows.append(row)
        if self.video is not None and self.phase != "grasp_lift" and now >= self.video_time - 1e-9:
            import cv2

            image = cv2.cvtColor(np.hstack([self.env.render_camera(camera) for camera in CAMERAS]), cv2.COLOR_RGB2BGR)
            cv2.putText(image, f"{self.phase} {now:.2f}s", (14, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            self.video.write(image)
            self.video_time = now + 0.04
        return bool(self.failure or (self.tracker and (self.tracker.terminated or self.tracker.truncated)))

    def move(self, phase, xyz, wrist, duration, *, stop_on_floor=False, seed=(0, 1.1, -1.30)):
        self.phase = phase
        self.goal = np.asarray(xyz)
        q, self.ik_error, _ = self.control.solve_position_ik(self.goal, wrist, arm_seed=seed)
        start = self.data.ctrl[self.arm].copy()
        end = np.r_[q, wrist]
        limits = self.model.actuator_ctrlrange[self.arm]
        if self.ik_error > 0.001 or np.any(end < limits[:, 0]) or np.any(end > limits[:, 1]):
            self.failure = f"{phase}_ik_or_actuator_limit"
            self.check_tick()
            return
        for fraction in self.motion_fractions(duration):
            self.data.ctrl[self.arm] = start + (end - start) * fraction
            self.control.advance(0.01)
            if self.failure or (stop_on_floor and self.support) or self.finished:
                return

    def motion_fractions(self, duration):
        t = np.linspace(0, 1, round(duration / 0.01) + 1)[1:]
        return t * t * (3 - 2 * t)

    @property
    def finished(self):
        return self.tracker is not None and (self.tracker.terminated or self.tracker.truncated)

    def wait(self, seconds):
        for _ in range(round(seconds / 0.01)):
            if self.failure or self.finished:
                return
            self.control.advance(0.01)

    def empty_path(self):
        self.env.reset(options={"diagnostic_spawn": TRIALS[0].spawn})
        self.control.set_gripper(0.25)
        self.phase = "empty"
        self.wait(0.4)
        path = [
            ([0.252, 0, 0.060], (0, 0), (0, -0.8, 1.5)),
            ([0.271, 0, 0.055], (1.618, 0.047), (0, 0.52, -0.56)),
            *[(p, w, (0, 1.1, -1.30)) for p, w in carry_waypoints(0.0, 0.047)],
            ([0.390, 0, 0.055], (1.23, 0.047), (0, 1.1, -1.30)),
            ([PLACE_X, 0, 0.055], (1.33, 0.047), (0, 1.1, -1.30)),
            ([PLACE_X, 0, 0.009], (LOWER_FLEX, 0.047), (0, 1.1, -1.30)),
        ]
        for position, wrist, seed in path:
            if self.failure:
                break
            self.move("empty", position, wrist, 1.4, seed=seed)
            self.wait(0.30)
        if not self.failure:
            self.control.set_gripper(RELEASE_RAD)
            self.wait(0.45)
            if not self.failure:
                self.move("empty", [PLACE_X, 0, 0.050], (1.30, 0.047), 1.4)
                self.wait(0.30)
        write_csv(self.folder / "empty-path.csv", self.rows)
        return not self.failure

    def execute(self, trial, seed=None):
        env = self.env
        options = {"diagnostic_spawn": trial.spawn} if seed is None else None
        start, info = env.reset(seed=seed, options=options)
        self.tracker = PlacementTracker(env.target_center_xy_m, env.target_side_length_m,
                                       env.success_hold_time_s, env.max_physics_time_s,
                                       initial_clean=not info["cube_other_contacts"])
        self.phase = "grasp_lift"
        # The existing scripted grasp produces its own detailed approach/lift trace.
        lift = run_lift(self.control, trial, self.folder, self.video, seed=seed,
                        should_stop=lambda: self.failure or self.finished)
        if not lift["lift_pass"] or self.failure:
            return self.report(trial.name, start, self.failure or lift["reason"])
        self.video_time = float(self.data.time) + 0.04
        self.carry_reference = self.control.eef_rotation().T @ (self.control.cube_geometry()[0] - self.control.eef_position())
        self.phase = "carry"
        for target in np.linspace(trial.close_rad, self.carry_grip_rad, 31)[1:]:
            self.control.set_gripper(target)
            self.wait(0.01)
            if self.failure or self.finished:
                return self.report(trial.name, start)
        for xyz, wrist in self.carry_targets(self.control.eef_position()[1], trial.roll):
            self.move("carry", xyz, wrist, 1.4)
            if self.failure or self.finished:
                return self.report(trial.name, start)
        save_views(env, self.folder, f"{trial.name}-carry")
        self.move("lower", [PLACE_X, 0, 0.009], (LOWER_FLEX, 0.047), 2.0, stop_on_floor=True)
        if self.failure or self.finished or not self.tracker.placed:
            return self.report(trial.name, start, self.failure or "supported_setdown_not_observed")
        save_views(env, self.folder, f"{trial.name}-lower")
        self.phase = "release"
        self.release_xy = self.control.cube_geometry()[0][:2].copy()
        start_angle, _ = self.control.gripper_state()
        for target in np.linspace(start_angle, RELEASE_RAD, 41)[1:]:
            self.control.set_gripper(target)
            self.wait(0.01)
            if self.failure or self.finished:
                break
        self.wait(0.30)
        self.release_settled_xy = self.control.cube_geometry()[0][:2].copy()
        save_views(env, self.folder, f"{trial.name}-release")
        if self.failure or self.finished:
            return self.report(trial.name, start)
        if self.detach_xy is None or self.control.contacts()["robot_cube_contact"]:
            return self.report(trial.name, start, "release_contact_persisted")
        self.move("retreat", [PLACE_X, 0, 0.050], (1.30, 0.047), 1.5)
        self.phase = "hold"
        self.wait(2.2)
        return self.report(trial.name, start)

    def report(self, name, start, reason=""):
        final, _ = self.env._state()
        success = self.tracker.terminated and not self.failure
        if success:
            outcome = "success"
        else:
            outcome = reason or self.failure or ("time_limit" if self.tracker.truncated else "placement_hold_not_met")
            save_views(self.env, self.folder, f"{name}-placement-failure")
        result = {
            "trial": name, "start_x_m": start[0], "start_y_m": start[1], "start_yaw_rad": start[3],
            "final_x_m": final[0], "final_y_m": final[1], "final_yaw_rad": final[3],
            "grasped": self.tracker.grasped, "lifted": self.tracker.lifted,
            "carried": self.tracker.carried, "placed": self.tracker.placed, "inside": self.tracker.inside,
            "held_s": self.tracker.longest_hold_s, "time_s": self.data.time,
            "success": success, "truncated": self.tracker.truncated,
            "last_phase": self.phase, "reason": outcome, "carry_max_slip_m": self.max_slip_m,
            "release_motion_to_detach_m": (None if self.detach_xy is None else float(np.linalg.norm(self.detach_xy - self.release_xy))),
            "release_total_motion_m": (None if self.release_xy is None else float(np.linalg.norm(final[:2] - self.release_xy))),
            "retreat_motion_m": (None if self.release_settled_xy is None else float(np.linalg.norm(final[:2] - self.release_settled_xy))),
            "recontact_after_detach": self.recontact_after_detach,
            "final_footprint_margin_m": self.rows[-1]["footprint_margin_m"],
        }
        write_csv(self.folder / f"{name}-placement.csv", self.rows)
        print(result, flush=True)
        return result


def probe_goal(env, folder):
    control = DiagnosticControl(env)
    env.reset()
    rows = []
    for height in (0.009, 0.025, 0.055, 0.080):
        for flex in (0.0, 1.16, 1.23, 1.33, 1.658):
            xyz = [*env.target_center_xy_m, height]
            q, error, rotation = control.solve_position_ik(xyz, (flex, 0.047), arm_seed=[0, 1.1, -1.3])
            rows.append({"x_m": xyz[0], "y_m": xyz[1], "z_m": height, "flex_rad": flex, "roll_rad": 0.047,
                         "ik_residual_m": error, "accepted": error <= 0.001,
                         "shoulder_pan_rad": q[0], "shoulder_lift_rad": q[1], "elbow_flex_rad": q[2],
                         "tilt_rad": np.arccos(np.clip(-rotation[2, 0], -1, 1))})
    write_csv(folder / "goal-ik.csv", rows)


def seeded_trial(env, seed):
    pose, _ = env.reset(seed=seed)
    x, y, _, yaw = pose
    # Choose a square-equivalent grasp direction. The actual seeded cube pose is untouched.
    direction = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    xy = np.array([x, y]) - 0.014 * np.array([np.cos(direction), np.sin(direction)])
    radial = np.arctan2(xy[1], xy[0])
    roll = 0.047 + direction - 1.3 * radial
    control = DiagnosticControl(env)
    flexes = []
    for height in (0.045, 0.010, 0.055):
        candidates = []
        for flex in np.linspace(1.13, 1.658, 45):
            _, error, orientation = control.solve_position_ik([*xy, height], (flex, roll), arm_seed=[radial, .60, -.45])
            candidates.append((error > 0.001, abs(1 + orientation[2, 0]), error, flex))
        flexes.append(min(candidates)[-1])
    return Trial(f"seed-{seed}", (x, y, direction), roll, *flexes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pick_place/full_diagnostics"))
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--seeds", action="store_true", help="also run unmodified random resets for seeds 0-9")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = PickPlaceEnv(render_mode="rgb_array")
    try:
        probe_goal(env, args.output_dir)
        empty = PlaceDiagnostic(env, args.output_dir)
        if not empty.empty_path():
            print(f"Empty route stopped: {empty.failure}", flush=True)
            save_views(env, args.output_dir, "empty-failure")
            return 1
        print("Empty route passed", flush=True)
        if args.video:
            import cv2

            with tempfile.TemporaryDirectory() as tmp:
                temp = Path(tmp) / "central.mp4"
                video = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), 25, (1280, 480))
                try:
                    if not video.isOpened():
                        raise RuntimeError("Could not open MP4 writer")
                    central = PlaceDiagnostic(env, args.output_dir, video).execute(TRIALS[0])
                finally:
                    video.release()
                shutil.copyfile(temp, args.output_dir / "central.mp4")
        else:
            central = PlaceDiagnostic(env, args.output_dir).execute(TRIALS[0])
        results = [central]
        if central["success"]:
            results.extend(PlaceDiagnostic(env, args.output_dir).execute(t) for t in TRIALS[1:])
            if args.seeds:
                results.extend(PlaceDiagnostic(env, args.output_dir).execute(seeded_trial(env, i), i) for i in range(10))
        write_csv(args.output_dir / "summary.csv", results)
        return 0 if central["success"] else 1
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
