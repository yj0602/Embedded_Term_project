"""Simulation-only transport comparisons for the improved Sensor36 demonstrator."""

import argparse
from contextlib import closing
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from .pilot_expert_demos import ReferenceExpert, tilt
from .sensor36 import CAPS, make_env


BUNDLE = Path("policies/sensor36_final")
PILOT = (*range(48200, 48206), *range(48300, 48304))
CONDITIONS = ("baseline", "ramp", "fixed_wrist", "lower", "tilt", "pace", "regrasp")


def make_simulation():
    return make_env(BUNDLE / "policy_control.yaml", BUNDLE / "calibration.json")


class TransportExpert(ReferenceExpert):
    def __init__(self, env, seed, perturbed, condition, *, trace=False):
        super().__init__(env, seed, improved=True, perturb=perturbed)
        self.condition = condition
        self.trace = trace
        self.transport_samples = []
        self.phase = None
        self.recovered = False

    def step(self, phase, *args, **kwargs):
        if self.trace and phase in ("carry", "lower"):
            if phase != self.phase:
                self.phase = phase
                self.record_transport()
            self.env.on_substep = self.record_transport
            try:
                return super().step(phase, *args, **kwargs)
            finally:
                self.env.on_substep = None
        self.phase = phase
        return super().step(phase, *args, **kwargs)

    def record_transport(self):
        env = self.env
        tcp = env.robot.eef_position()
        rotation = env.robot.eef_rotation()
        center, bottom, cube_rotation, _ = env._physical_snapshot()
        q = self.ctl.joint_positions()
        contacts = env.robot.contacts()
        self.transport_samples.append(dict(
            phase=self.phase, time_s=round(float(env.data.time), 6),
            fixed_n=contacts["fixed_n"], moving_n=contacts["moving_n"], floor_n=contacts["floor_n"],
            tcp_xyz_mm=(1000 * tcp).tolist(), cube_xyz_mm=(1000 * center).tolist(),
            cube_in_tcp_mm=(1000 * (rotation.T @ (center - tcp))).tolist(),
            cube_bottom_mm=1000 * (bottom - env.surface_z_m),
            cube_rotation=cube_rotation.tolist(),
            cube_tilt_deg=float(np.degrees(np.arccos(np.clip(cube_rotation[2, 2], -1, 1)))),
            approach_tilt_deg=float(np.degrees(tilt(rotation))),
            joint_target_rad=self.joint_target().tolist(), joint_actual_rad=q.tolist(),
            goal_distance_mm=float(1000 * np.linalg.norm(center[:2] - env.target_center_xy_m)),
        ))

    def place(self):
        self.carry_wrist = self.joint_target()[3:5]
        super().place()
        if (self.condition == "regrasp" and not self.done
                and self.failure in ("carry_lost_contact", "lower_lost_contact", "no_supported_setdown")):
            self.recover_pick()
            if not self.done and not self.failure:
                super().place()

    def recover_pick(self):
        """Wait for board support, re-open and regrasp from the new measured pose."""
        self.recovered = True
        self.failure = None
        env = self.env
        threshold = self.ctl.config["success"]["bilateral_and_floor_force_n"]
        hold = self.joint_target()
        for _ in range(round(.6 / env.control_period_s)):
            if self.done:
                return
            if env.robot.contacts()["floor_n"] >= threshold:
                break
            self.step("recover_settle", hold)
        if env.robot.contacts()["floor_n"] < threshold:
            return self.stop("recovery_no_floor_support")

        opened = hold.copy()
        opened[-1] = .25
        self.wait("recover_open", opened, .5)
        tcp = env.robot.eef_position()
        self.goto("recover_raise", [*tcp[:2], .045], self.joint_target()[4], self.joint_target()[3], .25)
        if self.done or self.failure:
            return
        self.pick(initial=False)
        contacts = env.robot.contacts()
        clearance = env.robot.cube_geometry()[1] - env.surface_z_m
        if not self.done and not self.failure and (
                min(contacts["fixed_n"], contacts["moving_n"]) < threshold
                or clearance < .010 or contacts["floor_n"] >= threshold):
            self.stop("recovery_lift_not_held")

    def summary(self):
        return {**super().summary(), "regrasp_attempted": self.recovered}

    def goto(self, phase, xyz, roll, flex, grip, *, direction=None, stop_on_place=False, scale=1.):
        if phase != "carry" or self.condition in ("baseline", "ramp", "pace", "regrasp"):
            return super().goto(phase, xyz, roll, flex, grip, direction=direction,
                                stop_on_place=stop_on_place, scale=scale)
        if self.done or self.failure:
            return
        target_tilt = 0.
        if self.condition == "fixed_wrist":
            flex, roll = self.carry_wrist
            direction = None
        elif self.condition == "lower":
            xyz = [*xyz[:2], .024]
        elif self.condition == "tilt":
            target_tilt = np.deg2rad(18.)
        goal = self.pose_for(xyz, roll, flex, grip, direction=direction, target_tilt=target_tilt)
        if goal is None:
            return self.stop("carry_unreachable")
        self.move(phase, goal, scale=scale)

    def move(self, phase, goal, *, correction=None, stop_on_place=False, scale=1.):
        if phase == "carry" and self.condition == "pace":
            scale /= .85  # Use the full existing driver increment in the expert plan.
        if phase != "carry" or self.condition != "ramp":
            return super().move(phase, goal, correction=correction, stop_on_place=stop_on_place, scale=scale)
        nominal_steps = int(np.ceil(np.max(np.abs(goal - self.joint_target()) / self.max_increment)))
        for k in range(nominal_steps + round(1.0 / self.env.control_period_s)):
            if self.done or self.failure:
                return
            remaining = np.max(np.abs(goal[:5] - self.joint_target()[:5]) / self.max_increment[:5])
            ramp_scale = min(1.0, (k + 1) / 4, max(.25, np.sqrt(remaining / 4)))
            self.step(phase, goal, scale=ramp_scale)
            if not self.info["bilateral_physics_ticks"]:
                return self.stop("carry_lost_contact")
            if np.max(np.abs(self.joint_target() - goal)) < .0018:
                return self.wait(phase, goal, .16)
        self.stop("carry_target_timeout")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=CONDITIONS)
    parser.add_argument("--seeds", type=int, nargs="+", default=PILOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace", action="store_true", help="capture transport states every 2 ms")
    args = parser.parse_args()
    if min(args.seeds) < 22000 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use unique development seeds >= 22000")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "settings.json").write_text(json.dumps({"command": sys.orig_argv, "condition": args.condition,
        "seeds": args.seeds, "caps_rad_s": CAPS.tolist(), "trace": args.trace}, indent=2), encoding="utf-8")
    with closing(make_simulation()) as env, (args.out / "episodes.jsonl").open("x", encoding="utf-8") as stream:
        for seed in args.seeds:
            for perturbed in (False, True):
                expert = TransportExpert(env, seed, perturbed, args.condition, trace=args.trace)
                expert.run()
                result = expert.summary()
                result["condition"] = args.condition
                result["peak_bottom_mm"] = max((r["bottom_mm"] for r in expert.rows), default=None)
                if args.trace:
                    name = f"transport_{seed}_{int(perturbed)}.jsonl.gz"
                    with gzip.open(args.out / name, "xt", encoding="utf-8", compresslevel=3) as trace:
                        trace.writelines(json.dumps(sample, allow_nan=False) + "\n" for sample in expert.transport_samples)
                    result["trace_file"] = name
                stream.write(json.dumps(result, allow_nan=False) + "\n")
                stream.flush()
                print(seed, perturbed, result["reason"], flush=True)


if __name__ == "__main__":
    main()
