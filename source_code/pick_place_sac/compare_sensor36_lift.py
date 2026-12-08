"""Run one controlled sensor36 lift diagnostic on development seeds 36000–36029."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path

import mujoco
import numpy as np
from stable_baselines3 import SAC

from .observation import CubeDetection
from .policy_adapter import file_sha256
from .robust_eval import limit_rates
from .sensor36 import CAPS, CONTRACT, FLAGS, make_env, rollout, summarize


SEEDS = range(36000, 36030)
SPEED_MULTIPLIERS = {"E0": 1.0, "E1_1p5": 1.5, "E1_2": 2.0, "E2": 1.0}
EXACT_CUBE_CONDITION = "E2"
STEADY_GRASP_S = 0.20
WINDOW_S = 1.28


class CurrentCubeDetection:
    """Diagnostic-only cube coordinates in the existing detector contract."""

    def __init__(self, env, *, enabled):
        self.env = env
        self.enabled = enabled
        self.nominal_detector = env.detector
        self.build_observation = env.observation.build
        self.build_features = env.features.update
        env.detector = self
        env.observation.build = self.observe
        env.features.update = self.features

    def detect(self):
        if not self.enabled:
            return self.nominal_detector.detect()
        center, _, rotation, _ = self.env._physical_snapshot()
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        return CubeDetection(center[:2], float(yaw), float(self.env.data.time))

    def observe(self, **measurements):
        # A current capture on every decision eliminates the sample-and-hold delay.
        if self.enabled:
            self.env.observation._next_sample = measurements["time_s"]
        return self.build_observation(**measurements)

    def features(self, obs33):
        if not self.enabled:
            return self.build_features(obs33)
        # sensor36 normally infers a new capture when age drops. Consecutive age=0
        # captures are new frames too. Keep the mapping and normalized age intact.
        if obs33[30] != 1 or obs33[31] != 0:
            raise RuntimeError("Expected a valid, current detection in E2")
        self.env.features.previous_age = None
        return self.build_features(obs33)


class LiftProbe:
    """Read physics at the same 2 ms samples used by the placement tracker."""

    def __init__(self, env, on_grasp=None):
        self.env = env
        self.on_grasp = on_grasp
        self.controller = env.controller
        self.threshold = self.controller.config["success"]["bilateral_and_floor_force_n"]
        self.window_ticks = round(WINDOW_S / env.model.opt.timestep)
        self.steady_ticks = round(STEADY_GRASP_S / env.model.opt.timestep)
        self.read_contacts = env.robot.contacts
        env.robot.contacts = self.contacts
        self.advance = env.step
        env.step = self.step

    def step(self, action):
        self.action = action
        self.request_mm = 1000 * action[:3] * self.controller.xyz_scale
        # Include only decisions that issued an action during the post-grasp window.
        ticks_before = self.sample_count
        result = self.advance(action)
        if self.sample_count > ticks_before:
            command = result[-1]["command"]
            self.window_decisions += 1
            self.window_ik_rejected += not command["accepted"]
        return result

    def snapshot(self, center, clearance, contacts):
        env, controller = self.env, self.controller
        rotation = env.robot.eef_rotation()
        cube_rotation = env._base_rotation().T @ env.data.geom_xmat[env._cube].reshape(3, 3)
        tcp = env.robot.eef_position()
        relative_xyz = center - tcp
        cube_yaw = np.arctan2(cube_rotation[1, 0], cube_rotation[0, 0])
        jaw_yaw = np.arctan2(rotation[1, 2], rotation[0, 2])
        yaw_error = (jaw_yaw - cube_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        actual = controller.joint_positions()
        targets = env.data.ctrl[controller.actuators]
        return dict(
            time_s=round(float(env.data.time), 6), action6=self.action.tolist(),
            requested_delta_xyz_mm=self.request_mm.tolist(),
            tcp_xyz_mm=(1000 * tcp).tolist(), cube_xyz_mm=(1000 * center).tolist(),
            cube_minus_tcp_xyz_mm=(1000 * relative_xyz).tolist(),
            cube_in_tcp_xyz_mm=(1000 * (rotation.T @ relative_xyz)).tolist(),
            cube_bottom_mm=1000 * clearance,
            gripper_actual_rad=float(actual[-1]), gripper_target_rad=float(targets[-1]),
            wrist_flex_roll_actual_rad=actual[3:5].tolist(), wrist_flex_roll_target_rad=targets[3:5].tolist(),
            fixed_n=contacts["fixed_n"], moving_n=contacts["moving_n"], floor_n=contacts["floor_n"],
            approach_axis=rotation[:, 0].tolist(),
            approach_tilt_deg=float(np.rad2deg(np.arccos(np.clip(-rotation[2, 0], -1, 1)))),
            cube_yaw_deg=float(np.rad2deg(cube_yaw)), jaw_yaw_deg=float(np.rad2deg(jaw_yaw)),
            jaw_minus_cube_yaw_deg=float(np.rad2deg(yaw_error)),
        )

    def contacts(self):
        contacts = self.read_contacts()
        tick = self.env._physics_ticks
        # The first contact read at a new tick precedes the tracker update.
        if tick <= self.last_tick:
            return contacts
        self.last_tick = tick
        center, lowest = self.env.robot.cube_geometry()
        clearance = lowest - self.env.surface_z_m
        self.peak_mm = max(self.peak_mm, 1000 * clearance)
        bilateral = min(contacts["fixed_n"], contacts["moving_n"]) >= self.threshold
        floor = contacts["floor_n"] >= self.threshold
        if bilateral and not floor:
            height = 1000 * clearance
            self.peak_held_mm = height if self.peak_held_mm is None else max(height, self.peak_held_mm)

        if self.grasp is None:
            if bilateral and self.env._bilateral_streak_ticks + 1 >= self.steady_ticks:
                self.anchor_tick = tick
                self.grasp = self.snapshot(center, clearance, contacts)
                self.last_held = self.grasp
                if self.on_grasp is not None:
                    self.on_grasp()
            return contacts

        if self.first_loss is None:
            state = self.snapshot(center, clearance, contacts)
            if bilateral:
                self.last_held = state
            else:
                self.first_loss = dict(previous=self.last_held, loss=state,
                                       already_lifted=bool(self.env.tracker.lifted))

        if tick <= self.anchor_tick + self.window_ticks:
            self.sample_count += 1
            self.bilateral_count += bilateral
            self.floor_count += floor
            self.sum_request += [np.linalg.norm(self.request_mm[:2]), self.request_mm[2]]
            self.end_tcp_mm = 1000 * self.env.robot.eef_position()
            self.end_cube_mm = 1000 * center
        return contacts

    def run(self, model, seed):
        self.last_tick = 0
        self.grasp = self.first_loss = self.last_held = None
        self.peak_mm = -np.inf
        self.peak_held_mm = None
        self.bilateral_count = self.floor_count = self.sample_count = 0
        self.window_decisions = self.window_ik_rejected = 0
        self.sum_request = np.zeros(2)
        result = rollout(model, self.env, seed)
        if result["steady_grasp"] != (self.grasp is not None):
            raise RuntimeError(f"Stable grasp sample disagrees with the evaluator for seed {seed}")
        window = None
        if self.sample_count:
            tcp = self.end_tcp_mm - self.grasp["tcp_xyz_mm"]
            cube = self.end_cube_mm - self.grasp["cube_xyz_mm"]
            window = dict(
                duration_s=self.sample_count * self.env.model.opt.timestep,
                bilateral_pct=100 * self.bilateral_count / self.sample_count,
                floor_supported_pct=100 * self.floor_count / self.sample_count,
                requested_xy_z_mm_per_decision=(self.sum_request / self.sample_count).tolist(),
                actual_tcp_delta_xyz_mm=tcp.tolist(), actual_cube_delta_xyz_mm=cube.tolist(),
                ik_rejected=self.window_ik_rejected, decisions=self.window_decisions,
            )
        return {**result, "first_unmet": next((name for name in FLAGS if not result[name]), None),
                "peak_cube_bottom_mm": self.peak_mm, "peak_unsupported_bilateral_mm": self.peak_held_mm,
                "first_steady_grasp": self.grasp, "first_contact_loss": self.first_loss, "post_grasp": window}


def aggregate(rows):
    summary = summarize(rows)
    stable = [row for row in rows if row["steady_grasp"]]
    windows = [row["post_grasp"] for row in stable if row["post_grasp"]]
    heights = [row["peak_unsupported_bilateral_mm"] for row in rows if row["peak_unsupported_bilateral_mm"] is not None]
    return {
        **summary,
        "success_among_all_pct": 100 * summary["is_success"] / len(rows),
        "lift_and_steady_grasp": sum(row["lifted"] for row in stable),
        "lift_given_steady_grasp_pct": 100 * sum(row["lifted"] for row in stable) / len(stable) if stable else None,
        "first_unmet_counts": dict(Counter(row["first_unmet"] or "success" for row in rows)),
        "mean_peak_cube_bottom_mm": float(np.mean([row["peak_cube_bottom_mm"] for row in rows])),
        "max_cube_bottom_mm": max(row["peak_cube_bottom_mm"] for row in rows),
        "max_unsupported_bilateral_mm": max(heights, default=None),
        "post_grasp_windows": len(windows),
        "mean_bilateral_pct": float(np.mean([w["bilateral_pct"] for w in windows])) if windows else None,
        "mean_requested_xy_z_mm_per_decision": np.mean(
            [w["requested_xy_z_mm_per_decision"] for w in windows], axis=0).tolist() if windows else None,
        "post_grasp_ik_rejected": sum(w["ik_rejected"] for w in windows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=SPEED_MULTIPLIERS)
    parser.add_argument("--after-grasp", action="store_true",
                        help="apply E1 or E2 only after the first stable grasp, with an E0 prefix")
    parser.add_argument("--out", type=Path, required=True, help="new output directory for this condition")
    args = parser.parse_args()
    if args.after_grasp and args.condition == "E0":
        parser.error("--after-grasp requires an E1 or E2 treatment")
    bundle = Path("policies/sensor36_final")
    policy, control, calibration = (bundle / name for name in ("policy.zip", "policy_control.yaml", "calibration.json"))
    model = SAC.load(policy, device="cpu")
    if getattr(model, "sensor36_contract", None) != CONTRACT:
        parser.error("Expected the sensor36 final policy")
    caps = CAPS * SPEED_MULTIPLIERS[args.condition]
    with closing(make_env(control, calibration, caps=None)) as env:
        exact = args.condition == EXACT_CUBE_CONDITION
        detection = CurrentCubeDetection(env, enabled=not args.after_grasp) if exact else None
        base_apply = env.controller.apply

        def set_caps(limits):
            env.controller.apply = base_apply
            limit_rates(env, limits)

        def apply_treatment():
            # Only the experiment condition changes. The policy still chooses every action.
            if detection is None:
                set_caps(caps)
            else:
                detection.enabled = True

        probe = LiftProbe(env, on_grasp=apply_treatment if args.after_grasp else None)
        args.out.mkdir(parents=True, exist_ok=False)
        rows = []
        with (args.out / "episodes.jsonl").open("x", encoding="utf-8") as stream:
            for seed in SEEDS:
                set_caps(CAPS if args.after_grasp else caps)
                if detection is not None:
                    detection.enabled = not args.after_grasp
                row = probe.run(model, seed)
                rows.append(row)
                print(seed, row["first_unmet"] or "success", flush=True)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
        report = dict(condition=args.condition, exact_cube_every_decision=exact,
                      treatment_start="first_steady_grasp" if args.after_grasp else "reset",
                      driver_speed_limits_rad_s=caps.tolist(), window_s=WINDOW_S,
                      control_period_s=env.control_period_s, physics_timestep_s=float(env.model.opt.timestep),
                      mujoco_version=mujoco.__version__,
                      sha256={p.name: file_sha256(p) for p in (policy, control, calibration)}, summary=aggregate(rows))
        with (args.out / "summary.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        print(json.dumps(report["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
