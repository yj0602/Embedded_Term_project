"""Closed-loop stage evaluation of existing 33D policies under domain-randomized sensing and control.

Every perturbation acts only on what the policy can observe (B's cube detection) or on how its
command reaches the joints (latency, C's driver speed limits). Physics, success judgement, the
official ready pose and spawn ranges stay unchanged. Ranges not measured on the robot are
labeled ``assumed``.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import yaml

from .expert_robust import MILESTONES
from .observation import CubeDetection
from .policy_adapter import PolicyAdapter, file_sha256, make_paired_env
from .real_robot_ik import DRIVER_SPEED_LIMITS_RAD_S
from .student_pilot import run_case
from .train_robust_expert import HOME


CONDITIONS = {
    "nominal": dict(source="training conditions"),
    "det_xy_2mm": dict(xy_sigma_m=.002, source="assumed: B detection XY error, Gaussian per camera sample"),
    "det_yaw_3deg": dict(yaw_sigma_rad=np.deg2rad(3), source="assumed: B detection yaw error"),
    "det_drop_30": dict(drop=.30, source="assumed: 30% of 0.1 s camera samples missing"),
    "latency_40ms": dict(latency_s=.04, source="assumed: one extra control period of command delay"),
    "driver_rate": dict(rate_limits=DRIVER_SPEED_LIMITS_RAD_S.tolist(),
                        source="C real_robot_ik.DRIVER_SPEED_LIMITS_RAD_S (week10 driver software limit)"),
    "combined": dict(xy_sigma_m=.002, yaw_sigma_rad=np.deg2rad(3), drop=.30, latency_s=.04,
                     source="assumed: detection error, misses and latency together"),
}
STAGE_NAMES = dict(approach="접근", aligned="정렬", steady_grasp="파지", lifted="리프트", carried="운반",
                   placed="안착", released="해제", is_success="2초 유지")


class PerturbedDetector:
    """Wrap the simulated Top detector; draws are reproducible per (seed, condition)."""

    def __init__(self, inner, *, xy_sigma_m=0.0, yaw_sigma_rad=0.0, drop=0.0):
        self.inner = inner
        self.env = inner.env
        self.xy_sigma_m, self.yaw_sigma_rad, self.drop = xy_sigma_m, yaw_sigma_rad, drop
        self.events = []
        self.next_seed = (0,)
        self.reset()

    def reset(self):
        self.drop_rng = np.random.default_rng([*self.next_seed, 1])
        self.noise_rng = np.random.default_rng([*self.next_seed, 2])
        self.samples = self.missed = 0

    def detect(self):
        self.samples += 1
        if self.drop and self.drop_rng.random() < self.drop:
            self.missed += 1
            return None
        detection = self.inner.detect()
        if detection is None or not (self.xy_sigma_m or self.yaw_sigma_rad):
            return detection
        xy = np.asarray(detection.plane_xy_m) + self.noise_rng.normal(0, self.xy_sigma_m, 2)
        yaw = detection.yaw_rad + self.noise_rng.normal(0, self.yaw_sigma_rad)
        return CubeDetection(xy, float(yaw), detection.captured_at_s)


def rate_limited_targets(prior, requested, step, *, uniform=False):
    """Limit target increments after IK. Infinite per-axis bounds leave those axes alone."""
    delta = np.asarray(requested) - np.asarray(prior)
    if uniform:
        active = np.abs(delta) > 0
        fraction = np.min(np.asarray(step)[active] / np.abs(delta[active]), initial=1.0)
        return prior + fraction * delta
    return np.clip(requested, prior - step, prior + step)


def limit_rates(env, limits):
    """Clamp each new joint target relative to the previous target in simulation."""
    controller = env.controller
    original = controller.apply
    step = np.asarray(limits) * env.control_period_s

    def apply(action):
        prior = controller.robot.data.ctrl[controller.actuators].copy()
        command = original(action)
        targets = rate_limited_targets(prior, command.targets_rad, step)
        controller.robot.data.ctrl[controller.actuators] = targets
        return replace(command, targets_rad=targets)

    controller.apply = apply


class _NoTeacher:
    """run_case asks for a label each step; evaluation needs none and nothing reaches the robot."""

    def predict(self, _obs, deterministic=True):
        return np.zeros(6, dtype=np.float32), None


def build_env(control, calibration, condition, out_dir):
    spec = CONDITIONS[condition]
    if spec.get("latency_s"):
        cfg = yaml.safe_load(Path(control).read_text(encoding="utf-8"))
        cfg.setdefault("timing", {})["command_latency_s"] = float(spec["latency_s"])
        control = Path(out_dir) / f"policy_control_{condition}.yaml"
        if not control.exists():
            control.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    env = make_paired_env(control, calibration)
    env.detector = PerturbedDetector(env.detector, xy_sigma_m=spec.get("xy_sigma_m", 0.0),
                                     yaw_sigma_rad=spec.get("yaw_sigma_rad", 0.0), drop=spec.get("drop", 0.0))
    if spec.get("rate_limits"):
        limit_rates(env, spec["rate_limits"])
    return env


def first_failed(row):
    return next((STAGE_NAMES[k] for k in MILESTONES if not row[k]), None)


def cases(split):
    if split == "central":
        return list(HOME)
    if split == "random20":
        return [(24900 + i, None) for i in range(10)] + [(31300 + i, None) for i in range(10)]
    if split.startswith("seeds:"):
        first, count = map(int, split[6:].split("+"))
        return [(first + i, None) for i in range(count)]
    raise ValueError(split)


def evaluate(args):
    out = args.run_dir
    out.mkdir(parents=True, exist_ok=True)
    log = out / "episodes.jsonl"
    done = set()
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add((row["policy"], row["condition"], row["seed"]))
    policies = dict(zip(args.names, args.policy, strict=True))
    meta = dict(policies={n: dict(path=str(p), sha256=file_sha256(p)) for n, p in policies.items()},
                control=str(args.control), control_sha256=file_sha256(args.control),
                calibration=str(args.calibration), conditions={c: CONDITIONS[c] for c in args.conditions},
                splits=args.splits)
    (out / f"meta_{int(time.time())}.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
    for k, condition in enumerate(args.conditions):
        env = build_env(args.control, args.calibration, condition, out)
        try:
            for name, path in policies.items():
                policy = PolicyAdapter(path)
                for split in args.splits:
                    if split == "central" and condition != "nominal" and not args.central_all:
                        continue
                    for seed, spawn in cases(split):
                        if seed < 22000:
                            raise ValueError("Development seeds only")
                        if (name, condition, seed) in done:
                            continue
                        env.detector.next_seed = (seed, k)
                        started = time.perf_counter()
                        row, _ = run_case(env, _NoTeacher(), seed, spawn, student=policy, collect=False)
                        row = {key: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for key, v in row.items()}
                        row.update(policy=name, condition=condition, split=split, first_failed=first_failed(row),
                                   camera_samples=env.detector.samples, camera_missed=env.detector.missed,
                                   wall_s=round(time.perf_counter() - started, 2))
                        with log.open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(row, default=float) + "\n")
                        print(name, condition, seed, "".join("1" if row[m] else "0" for m in MILESTONES),
                              row["outcome"], row["wall_s"], flush=True)
        finally:
            env.close()
    summarize(out)


def summarize(out):
    rows = [json.loads(line) for line in (out / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    table = {}
    for row in rows:
        key = f'{row["policy"]}|{row["condition"]}|{row["split"]}'
        entry = table.setdefault(key, dict(n=0, **{m: 0 for m in MILESTONES}, outcomes={}, first_failed={}))
        entry["n"] += 1
        for m in MILESTONES:
            entry[m] += bool(row[m])
        entry["outcomes"][row["outcome"]] = entry["outcomes"].get(row["outcome"], 0) + 1
        failed = row["first_failed"] or "성공"
        entry["first_failed"][failed] = entry["first_failed"].get(failed, 0) + 1
    (out / "summary.json").write_text(json.dumps(table, indent=2, ensure_ascii=False), encoding="utf-8")
    for key, entry in sorted(table.items()):
        print(key, entry["n"], "/".join(str(entry[m]) for m in MILESTONES))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, action="append", required=True)
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    parser.add_argument("--splits", nargs="+", default=["central", "random20"])
    parser.add_argument("--central-all", action="store_true", help="Also run central cases under perturbations")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.run_dir)
        return
    evaluate(args)


if __name__ == "__main__":
    main()
