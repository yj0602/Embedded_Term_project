"""Record deterministic sensor36 development runs through the existing evaluator.

Each JSONL row pairs the policy input at start_time_s with the command and the
physical state at time_s. XYZ uses base_link and angles use radians. Contact
flags are sampled at the end of the decision; interval counts and peak heights
also cover the physics substeps. Joint order is stored in evaluation.json.
"""

import argparse
from contextlib import closing
import gzip
import json
from pathlib import Path

import mujoco
import numpy as np
from stable_baselines3 import SAC

from .env import ROBOT_JOINTS
from .policy_adapter import file_sha256
from .robust_eval import limit_rates
from .sensor36 import CAPS, CONTRACT, FLAGS, make_env, rollout, summarize


def json_array(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


class StepTrace:
    def __init__(self, env):
        self.env = env
        self.controller = env.controller
        self.scratch = mujoco.MjData(env.model)
        self.force_threshold = self.controller.config["success"]["bilateral_and_floor_force_n"]
        self.build_features = env.features.update
        env.features.update = self.observe
        self.apply_command = self.controller.apply
        self.controller.apply = self.capture_command
        limit_rates(env, CAPS)
        self.advance = env.step
        env.step = self.step
        env.on_substep = self.sample_height

    def observe(self, obs33):
        self.obs33 = obs33
        self.obs36 = self.build_features(obs33)
        return self.obs36

    def capture_command(self, action):
        command = self.apply_command(action)
        self.pre_cap_targets = command.targets_rad.copy()
        return command

    def target_tcp(self, targets):
        env = self.env
        self.scratch.qpos[:] = env.data.qpos
        self.scratch.qpos[self.controller.qpos_index] = targets
        mujoco.mj_kinematics(env.model, self.scratch)
        return env._world_to_base(self.scratch.site_xpos[env.robot.eef_site])

    def sample_height(self):
        env = self.env
        clearance = env.robot.cube_geometry()[1] - env.surface_z_m
        self.peak_clearance = max(self.peak_clearance, clearance)
        if self.peak_bilateral_clearance is None or clearance > self.peak_bilateral_clearance:
            contacts = env.robot.contacts()
            if min(contacts["fixed_n"], contacts["moving_n"]) >= self.force_threshold:
                self.peak_bilateral_clearance = clearance

    def step(self, action):
        env, controller = self.env, self.controller
        if self.step_number == 0:
            spawn, _ = env._state()
            self.spawn = spawn[[0, 1, 3]].tolist()
        start_time = float(env.data.time)
        tcp_before = env.robot.eef_position()
        cube_before, _, rotation, _ = env._physical_snapshot()
        joints_before = controller.joint_positions()
        prior_targets = env.data.ctrl[controller.actuators].copy()
        obs33 = self.obs33
        # The evaluator receives the vector returned by the previous reset/step.
        obs36 = self.obs36
        last_xy = env.features.cube.copy() if env.features.seen else None
        last_age = env.features.since_s if env.features.seen else None
        self.peak_clearance = -np.inf
        self.peak_bilateral_clearance = None

        result = self.advance(action)
        _, reward, _, _, info = result
        self.step_number += 1
        command = info["command"]
        targets = command["targets_rad"]
        limited = targets != self.pre_cap_targets
        placement = info["placement"]
        flags = {key: bool(info[key]) for key in (*FLAGS, "grasped")}
        for key, achieved in flags.items():
            if achieved and key not in self.first_stage_time:
                self.first_stage_time[key] = round(float(env.data.time), 6)

        row = dict(
            step=self.step_number, start_time_s=start_time, time_s=float(env.data.time),
            action6=action, obs33=obs33, obs36=obs36,
            last_cube_detection_xy_m=last_xy, last_cube_detection_age_s=last_age,
            cube_before_xyz_m=cube_before, cube_before_yaw_rad=float(np.arctan2(rotation[1, 0], rotation[0, 0])),
            tcp_before_xyz_m=tcp_before, tcp_requested_xyz_m=command["requested_xyz_m"],
            tcp_ik_xyz_m=command["solved_xyz_m"], tcp_pre_cap_fk_xyz_m=self.target_tcp(self.pre_cap_targets),
            tcp_target_xyz_m=self.target_tcp(targets), tcp_actual_xyz_m=info["tcp_xyz_m"],
            cube_xyz_m=placement["cube_center_m"],
            cube_center_height_m=float(placement["cube_center_m"][2] - env.surface_z_m),
            cube_bottom_clearance_m=float(placement["cube_lowest_m"] - env.surface_z_m),
            cube_min_clearance_m=info["minimum_clearance_m"], cube_peak_clearance_m=self.peak_clearance,
            cube_peak_bilateral_clearance_m=self.peak_bilateral_clearance,
            cube_relative_tcp_m=placement["cube_relative_tcp_m"],
            gripper_requested_rad=float(np.interp(action[5], (-1, 1), controller.gripper_range)),
            gripper_target_rad=float(targets[-1]), gripper_actual_rad=float(info["robot_qpos_rad"][-1]),
            fixed_contact=bool(placement["fixed_n"] >= self.force_threshold), fixed_contact_n=placement["fixed_n"],
            moving_contact=bool(placement["moving_n"] >= self.force_threshold), moving_contact_n=placement["moving_n"],
            floor_supported=bool(placement["floor_n"] >= self.force_threshold), floor_contact_n=placement["floor_n"],
            robot_cube_contact=bool(placement["robot_contact"]), bilateral_ticks=int(info["bilateral_physics_ticks"]),
            unsupported_ticks=int(info["unsupported_physics_ticks"]), physics_ticks=int(info["decision_physics_ticks"]),
            bilateral_streak_s=info["longest_bilateral_contact_s"], contact_loss_events=int(info["contact_loss_events"]),
            ik_accepted=bool(command["accepted"]), ik_residual_m=(command["ik_residual_m"]
                if np.isfinite(command["ik_residual_m"]) else None),
            ik_motion_scale=command["motion_scale"], command_reason=command["reason"],
            joint_before_rad=joints_before, joint_prior_target_rad=prior_targets,
            joint_pre_cap_target_rad=self.pre_cap_targets, joint_target_rad=targets,
            joint_actual_rad=info["robot_qpos_rad"], joint_actual_velocity_rad_s=env.data.qvel[controller.qvel_index],
            rate_limited=bool(limited.any()), rate_limited_by_joint=limited,
            stages=flags, hold_s=info["held_s"], inside_target=bool(placement["inside"]),
            reward=reward, end_reason=info["end_reason"],
        )
        self.stream.write(json.dumps(row, default=json_array, allow_nan=False, separators=(",", ":")) + "\n")
        return result

    def run(self, model, seed, out):
        self.step_number = 0
        self.first_stage_time = {}
        trace_file = f"seed_{seed}.jsonl.gz"
        with gzip.open(out / trace_file, "xt", encoding="utf-8", compresslevel=3) as self.stream:
            row = rollout(model, self.env, seed)
        return {**row, "initial_spawn_xy_yaw": self.spawn, "first_stage_time_s": self.first_stage_time,
                "first_unmet_stage": next((key for key in FLAGS if not row[key]), None), "trace_file": trace_file}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("policies/sensor36_final"))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(36000, 36030)))
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    if min(args.seeds) < 22000 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use unique development seeds >= 22000")
    policy = args.bundle / "policy.zip"
    control = args.bundle / "policy_control.yaml"
    calibration = args.bundle / "calibration.json"
    model = SAC.load(policy, device="cpu")
    if getattr(model, "sensor36_contract", None) != CONTRACT:
        parser.error("Expected a sensor36 policy")
    with closing(make_env(control, calibration, caps=None)) as env:
        if env.command_latency_s != 0:
            parser.error("This trace requires one immediate command per decision (zero configured latency)")
        args.out.mkdir(parents=True, exist_ok=False)
        trace = StepTrace(env)
        rows = []
        for seed in args.seeds:
            row = trace.run(model, seed, args.out)
            rows.append(row)
            print(json.dumps(row), flush=True)
        summary = summarize(rows)
        report = dict(
            summary=summary, episodes=rows, joint_order=ROBOT_JOINTS,
            action_order=["delta_x", "delta_y", "delta_z", "delta_wrist_roll", "delta_wrist_flex", "gripper_target"],
            bundle=str(args.bundle), sha256={p.name: file_sha256(p) for p in (policy, control, calibration)},
            control_period_s=env.control_period_s, physics_timestep_s=float(env.model.opt.timestep),
            driver_speed_limits_rad_s=CAPS.tolist(), surface_z_m=env.surface_z_m,
            evaluation_reward="sensor36.make_env default shaped with calibration",
        )
        with (args.out / "evaluation.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
