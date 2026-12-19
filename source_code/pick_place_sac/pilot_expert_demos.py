"""Compare and replay small simulation-only Sensor36 expert demonstrations."""

import argparse
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

from .diagnose_place import RELEASE_RAD, TRANSPORT_GRIP_RAD
from .diagnose_policy_task import reference_action
from .policy_adapter import file_sha256
from .sensor36 import CAPS, FLAGS, make_env, relabel


TRANSPORT_Z_M = .030
RELEASE_TRAVEL_M = .007
PICKUP_EXTRA_DEPTH_M = .003


def quarter_angle(angle):
    return (angle + np.pi / 4) % (np.pi / 2) - np.pi / 4


def jaw_yaw(rotation):
    return np.arctan2(rotation[1, 2], rotation[0, 2])


def tilt(rotation):
    return np.arccos(np.clip(-rotation[2, 0], -1, 1))


@dataclass(frozen=True)
class Grasp:
    xy: np.ndarray
    direction: float
    height: float


class ReferenceExpert:
    """Retimed legacy pick/place path or geometry-gated expert labels in the same action loop."""

    def __init__(self, env, seed, improved, perturb):
        self.env = env
        self.ctl = env.controller
        self.pose = mujoco.MjData(env.model)
        self.max_increment = 0.85 * CAPS * env.control_period_s
        self.improved = improved
        self.perturb = perturb
        self.sign = 1 if seed % 2 == 0 else -1
        self.seed = seed
        self.obs, self.info = env.reset(seed=seed)
        self.spawn = self.info["initial_spawn"]
        self.actions, self.labels, self.observations, self.rows = [], [], [], []
        self.done = False
        self.failure = None
        self.perturb_executed = False

    def joint_target(self):
        return self.env.data.ctrl[self.ctl.actuators].copy()

    def sample(self):
        center, bottom, cube_rotation, _ = self.env._physical_snapshot()
        yaw = np.arctan2(cube_rotation[1, 0], cube_rotation[0, 0])
        tcp = self.env.robot.eef_position()
        rotation = self.env.robot.eef_rotation()
        contacts = self.env.robot.contacts()
        return dict(time_s=round(float(self.env.data.time), 6),
                    yaw_error_deg=float(np.rad2deg(abs(quarter_angle(jaw_yaw(rotation) - yaw)))),
                    approach_tilt_deg=float(np.rad2deg(tilt(rotation))),
                    tcp_xyz_m=tcp.tolist(), cube_xyz_m=center.tolist(),
                    bottom_mm=1000 * (bottom - self.env.surface_z_m),
                    gripper_target_rad=float(self.joint_target()[-1]),
                    gripper_actual_rad=float(self.ctl.joint_positions()[-1]),
                    fixed_n=contacts["fixed_n"], moving_n=contacts["moving_n"], floor_n=contacts["floor_n"])

    def action_to(self, goal, scale):
        prior = self.joint_target()
        delta = goal - prior
        fraction = 1. / max(1., np.max(np.abs(delta[:5]) / (scale * self.max_increment[:5])))
        target = prior + fraction * delta
        target[-1] = goal[-1]  # Absolute action; the existing controller applies the speed cap.
        action, _ = reference_action(self.env, self.pose, target)
        return np.clip(action, -1, 1).astype(np.float32)

    def step(self, phase, goal, correction=None, *, scale=1.):
        action = self.action_to(goal, scale)
        label = action if correction is None else self.action_to(correction, scale)
        self.observations.append(self.obs)
        self.labels.append(label)
        self.actions.append(action)
        self.obs, _, terminated, truncated, self.info = self.env.step(action)
        self.done = terminated or truncated
        self.rows.append(dict(phase=phase, **self.sample(), ik_accepted=bool(self.info["command"]["accepted"]),
                              bilateral_ticks=int(self.info["bilateral_physics_ticks"]),
                              physics_ticks=int(self.info["decision_physics_ticks"]),
                              unsupported_ticks=int(self.info["unsupported_physics_ticks"]),
                              stages={key: bool(self.info[key]) for key in FLAGS}))

    def move(self, phase, goal, *, correction=None, stop_on_place=False, scale=1.):
        target_ticks = int(np.ceil(np.max(np.abs(goal - self.joint_target()) / (scale * self.max_increment))))
        settle_ticks = round(1.0 / self.env.control_period_s)
        for _ in range(target_ticks + settle_ticks):
            if self.done or self.failure:
                return
            self.step(phase, goal, correction, scale=scale)
            if stop_on_place and self.info["placed"]:
                return
            if phase in ("carry", "lower") and not self.info["bilateral_physics_ticks"]:
                return self.stop(f"{phase}_lost_contact")
            if np.max(np.abs(self.joint_target() - goal)) < 0.0018:
                self.wait(phase, goal, 0.16, correction=correction)
                return
        self.failure = f"{phase}_target_timeout"

    def wait(self, phase, goal, seconds, *, correction=None):
        for _ in range(round(seconds / self.env.control_period_s)):
            if self.done or self.failure:
                return
            self.step(phase, goal, correction)

    def grasp(self):
        center, _, rotation, _ = self.env._physical_snapshot()
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        radial = np.arctan2(center[1], center[0]) if self.improved else 0.0
        direction = radial + quarter_angle(yaw - radial)
        xy = center[:2] - 0.014 * np.array([np.cos(direction), np.sin(direction)])
        height = (self.env.surface_z_m + self.ctl.config["reward"]["grasp_height_above_surface_m"] - PICKUP_EXTRA_DEPTH_M
                  if self.improved else 0.010)
        return Grasp(xy, direction, height)

    def pose_for(self, xyz, roll, flex, grip, *, direction=None, target_tilt=0.):
        guess = np.r_[np.arctan2(xyz[1], xyz[0]), .60, -.45, self.joint_target()[3:]]
        best = None
        # Legacy flex scan via the existing position IK, with an optional FK roll correction.
        flexes = [flex] if flex is not None else np.linspace(1.13, self.ctl.high[3], 45)
        for angle in flexes:
            candidate_roll = roll
            for _ in range(3 if direction is not None else 1):
                pose, residual, rot = self.ctl.solve_pose(xyz, candidate_roll, angle, prior=guess, limit_step=False)
                if pose is None:
                    break
                yaw_error = 0. if direction is None else quarter_angle(jaw_yaw(rot) - direction)
                score = abs(tilt(rot) - target_tilt) + 2 * abs(yaw_error)
                if best is None or score < best[0]:
                    best = score, np.r_[pose, grip]
                if abs(yaw_error) < np.deg2rad(0.2):
                    break
                candidate_roll = np.clip(candidate_roll - yaw_error, self.ctl.low[4], self.ctl.high[4])
        return None if best is None else best[1]

    def goto(self, phase, xyz, roll, flex, grip, *, direction=None, stop_on_place=False, scale=1.):
        if self.done or self.failure:
            return
        goal = self.pose_for(xyz, roll, flex, grip, direction=direction)
        if goal is None:
            self.failure = f"{phase}_unreachable"
            return
        self.move(phase, goal, stop_on_place=stop_on_place, scale=scale)

    def place(self):
        # Both grasp variants use the same loaded path: hold jaw yaw, re-center
        # the cube over the goal, and lower with both contacts intact.
        env = self.env
        direction = jaw_yaw(env.robot.eef_rotation())
        # Leave margin for the cube to shift as the moving jaw opens.
        place_center = env.target_center_xy_m - RELEASE_TRAVEL_M * np.array([np.cos(direction), np.sin(direction)])
        tcp = env.robot.eef_position()
        center, _, _, _ = env._physical_snapshot()
        goal_xy = tcp[:2] + place_center - center[:2]
        for xy in ((tcp[:2] + goal_xy) / 2, goal_xy):
            self.goto("carry", [*xy, TRANSPORT_Z_M], self.joint_target()[4], None, TRANSPORT_GRIP_RAD,
                      direction=direction)
        if self.done or self.failure:
            return
        tcp = env.robot.eef_position()
        center, _, _, _ = env._physical_snapshot()
        goal_xy = tcp[:2] + place_center - center[:2]
        # Account for in-hand movement over the transport. Stop the descent on
        # the existing placement signal and open from that pose.
        self.goto("lower", [*goal_xy, .009], self.joint_target()[4], None, TRANSPORT_GRIP_RAD,
                  direction=direction, stop_on_place=True, scale=.35)
        if self.done or self.failure:
            return
        if not self.info["placed"]:
            return self.stop("no_supported_setdown")
        release = self.joint_target()
        release[-1] = RELEASE_RAD
        self.wait("release", release, 1.1)
        self.goto("retreat", [*goal_xy, .050], self.joint_target()[4], None, RELEASE_RAD, direction=direction)
        self.wait("hold", self.joint_target(), 2.2)

    def pick(self, *, initial=True):
        opened = .25
        grip = .070 if self.improved else .075
        if initial:
            self.goto("raise", [.252, 0., .060], 0., 0., opened)
        grasp = self.grasp()
        roll = .047 + grasp.direction - 1.3 * np.arctan2(grasp.xy[1], grasp.xy[0])
        direction = grasp.direction if self.improved else None
        above = self.pose_for([*grasp.xy, .045], roll, None, opened, direction=direction)
        if above is None:
            return self.stop("above_unreachable")
        self.move("above", above)

        if initial and self.perturb and not self.done and not self.failure:
            # The same finite deviation and deadline in both conditions, using ordinary actions.
            displaced = self.pose_for([grasp.xy[0], grasp.xy[1] + self.sign * .006, .045],
                                      above[4] + self.sign * .12, above[3], opened)
            if displaced is None:
                return self.stop("perturb_unreachable")
            self.perturb_executed = True
            self.move("perturb", displaced, correction=above)
            self.move("recover", above)

        if self.improved:
            grasp = self.grasp()  # Replan with the actual cube position after approach/perturbation.
            roll = .047 + grasp.direction - 1.3 * np.arctan2(grasp.xy[1], grasp.xy[0])
            direction = grasp.direction
        self.goto("approach", [*grasp.xy, grasp.height], roll, None, opened, direction=direction)
        if self.done or self.failure:
            return
        close_state = self.sample()
        self.preclose = close_state
        alignment_ok = (close_state["yaw_error_deg"] <= 3 and close_state["approach_tilt_deg"] <= 12
                        and np.linalg.norm(np.array(close_state["tcp_xyz_m"]) - [*grasp.xy, grasp.height]) <= .002)
        if self.improved and not alignment_ok:
            return self.stop("preclose_alignment")
        target = self.joint_target()
        target[-1] = grip
        self.wait("close", target, .56 if not self.improved else .64)
        if self.done or self.failure:
            return
        contacts = self.env.robot.contacts()
        if self.improved and (not self.info["steady_grasp"] or min(contacts["fixed_n"], contacts["moving_n"]) < .25):
            return self.stop("close_contact_not_stable")
        grip = TRANSPORT_GRIP_RAD if self.improved else grip
        for z in ((.018, .024, TRANSPORT_Z_M) if self.improved else (TRANSPORT_Z_M,)):
            self.goto("lift", [*grasp.xy, z], roll, None, grip, direction=direction)
        if self.done or self.failure:
            return
        if self.improved and not self.info["lifted"]:
            return self.stop("no_lift_before_carry")

    def run(self):
        self.pick()
        if not self.done and not self.failure:
            self.place()

    def stop(self, reason):
        self.failure = reason

    def summary(self):
        threshold = self.ctl.config["success"]["bilateral_and_floor_force_n"]
        stable = next((row for row in self.rows if row["stages"]["steady_grasp"]), None)
        lift_rows = [row for row in self.rows if row["phase"] == "lift"]
        carried = next((row for row in self.rows if row["phase"] == "carry"), None)
        held = [row["bottom_mm"] for row in lift_rows if min(row["fixed_n"], row["moving_n"]) >= threshold
                and row["floor_n"] < threshold]
        ticks = sum(row["physics_ticks"] for row in lift_rows)
        return dict(seed=self.seed, variant="improved" if self.improved else "legacy_reference",
                    spawn_xy_yaw=self.spawn, perturbed=self.perturb, perturb_executed=self.perturb_executed,
                    terminal=self.done, reason=self.failure or self.info["end_reason"] or "hold_not_met",
                    time_s=float(self.env.data.time), preclose=getattr(self, "preclose", None), stable=stable,
                    lift_peak_bilateral_mm=max(held, default=None),
                    lift_bilateral_pct=100 * sum(r["bilateral_ticks"] for r in lift_rows) / ticks if ticks else None,
                    first_carry_had_lift=bool(lift_rows and lift_rows[-1]["stages"]["lifted"]) if carried else None,
                    lift_xy_mm=1000 * float(np.linalg.norm(np.array(lift_rows[-1]["tcp_xyz_m"][:2]) - stable["tcp_xyz_m"][:2]))
                    if lift_rows and stable else None,
                    **{key: bool(self.info.get(key)) for key in FLAGS})


def replay(env, expert):
    obs, _ = env.reset(seed=expert.seed)
    max_error = 0.
    for expected, action in zip(expert.observations, expert.actions, strict=True):
        max_error = max(max_error, float(np.max(np.abs(obs - expected))))
        obs, _, terminated, truncated, info = env.step(action)
    return bool(info["is_success"] and terminated), max_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(48200, 48206)))
    parser.add_argument("--variant", choices=("both", "legacy", "improved"), default="both")
    args = parser.parse_args()
    if min(args.seeds) < 22000 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use unique development seeds >= 22000")
    bundle = Path("policies/sensor36_final")
    control, calibration = bundle / "policy_control.yaml", bundle / "calibration.json"
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "settings.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(seeds=args.seeds, variant=args.variant, control_period_s=.04,
                       command=sys.orig_argv, evaluation_reward="shaped with existing calibration",
                       transport_z_m=TRANSPORT_Z_M, release_travel_m=RELEASE_TRAVEL_M,
                       improved_pickup_extra_depth_m=PICKUP_EXTRA_DEPTH_M,
                       driver_limits_rad_s=CAPS.tolist(), mujoco_version=mujoco.__version__,
                       sha256={p.name: file_sha256(p) for p in (control, calibration, Path(__file__))}), stream, indent=2)
    with closing(make_env(control, calibration)) as env, (args.out / "episodes.jsonl").open("x", encoding="utf-8") as stream:
        for improved in (False, True):
            if args.variant != "both" and improved != (args.variant == "improved"):
                continue
            for seed in args.seeds:
                for perturbed in (False, True):
                    expert = ReferenceExpert(env, seed, improved, perturbed)
                    expert.run()
                    row = expert.summary()
                    stem = f"{row['variant']}_{seed}_{'perturbed' if perturbed else 'clean'}"
                    if row["is_success"]:
                        reproduced, error = replay(env, expert)
                        row.update(replay_success=reproduced, replay_max_sensor36_error=error)
                        if reproduced and error == 0:
                            with (args.out / f"{stem}.npz").open("xb") as trajectory:
                                raw = np.asarray(expert.labels)
                                np.savez_compressed(trajectory, obs36=np.asarray(expert.observations),
                                                    executed=np.asarray(expert.actions), raw_labels=raw,
                                                    labels=relabel(raw), phase=[r["phase"] for r in expert.rows])
                    with (args.out / f"{stem}.jsonl").open("x", encoding="utf-8") as trace:
                        for sample in expert.rows:
                            trace.write(json.dumps(sample, allow_nan=False) + "\n")
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    print(stem, row["reason"], flush=True)


if __name__ == "__main__":
    main()
