"""Collect sensor-only student visits and score a small fixed follow-up suite."""

import argparse
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from .pipeline import control_digest
from .student_pilot import MILESTONES, PHASES, PairedEnv, digest, run_case, save_json, setup
from .student_policy import load_student
from .train_expert import load_expert
from .train_robust_expert import DEVELOPMENT, HOME


def collection_cases(first, count):
    for i in range(count):
        seed = first + i
        rng = np.random.default_rng(seed)
        spread = (.008, .011, .23) if i % 4 != 3 else (.030, .060, np.pi)
        yield seed, np.array([.300, 0, 0]) + rng.uniform(-1, 1, 3) * spread


def evaluate_case(env, teacher, student, seed, spawn, cap, *, diagnostic=False):
    hold = []
    first_release = []
    physics = []
    losses = 0
    drops = 0
    loaded = False
    previous_floor = False

    def frame(env, info, phase, _done):
        nonlocal losses, drops, loaded, previous_floor
        if diagnostic and "command" in info:
            command = info["command"]
            tcp = np.asarray(info["tcp_xyz_m"])
            center, _, rotation, corners = env._physical_snapshot()
            goal = center[:2] - env.target_center_xy_m
            margin = env.target_side_length_m / 2 - np.abs(corners[:, :2] - env.target_center_xy_m).max()
            solved = command["solved_xyz_m"]
            floor = info["placement"]["floor_n"] >= env.controller.config["success"]["bilateral_and_floor_force_n"]
            if info["lifted"] and not info["placed"]:
                losses += int(info["contact_loss_events"])
                loaded |= bool(info["loaded_physics_ticks"])
                if loaded and floor and not previous_floor and info["bilateral_physics_ticks"] < info["decision_physics_ticks"]:
                    drops += 1
                    loaded = False
            previous_floor = floor
            physics.append(dict(
                time_s=info["physics_time_s"], requested_error_mm=float(np.linalg.norm(tcp-command["requested_xyz_m"])*1000),
                solved_error_mm=float(np.linalg.norm(tcp-solved)*1000) if solved is not None else None,
                ik_accepted=command["accepted"], goal_error_mm=float(np.linalg.norm(goal)*1000),
                cube_goal_xy_mm=(goal*1000).tolist(), footprint_margin_mm=float(margin*1000),
                cube_yaw_rad=float(np.arctan2(rotation[1, 0], rotation[0, 0])),
                aperture_rad=float(info["robot_qpos_rad"][-1]), held_s=info["held_s"],
                robot_contact=info["placement"]["robot_contact"],
            ))
        if phase != "hold":
            return
        grip = float(info["robot_qpos_rad"][-1])
        if not first_release:
            first_release.append(info["physics_time_s"])
        if info["physics_time_s"] - first_release[0] <= 2.0:
            hold.append(grip)

    row, samples = run_case(env, teacher, seed, spawn, student=student, cap=cap, frame=frame)
    phase = np.asarray([s[4] for s in samples])
    chosen = np.stack([s[3] for s in samples])
    labels = np.stack([s[2] for s in samples])
    visible = np.asarray([s[0][30] > .5 for s in samples])
    goal_distance = np.linalg.norm(np.stack([s[1][29:31] for s in samples]), axis=1) * .09
    early = (phase >= 4) & (phase < 7) & (chosen[:, 5] > .65) & (goal_distance > .025)
    errors = np.abs(chosen-labels).mean(axis=1)
    row["premature_open"] = bool(np.any(early))
    row["reclose_after_release"] = any(q < .54 for q in hold)
    row["minimum_sampled_open_rad"] = min(hold) if hold else None
    row["motion_action_p95"] = float(np.percentile(np.abs(np.diff(chosen, axis=0))[:, :5], 95))
    row["obscured_error_sum"] = float(errors[~visible].sum())
    row["obscured_steps"] = int((~visible).sum())
    if diagnostic:
        row["transport_contact_loss_events"] = losses
        row["transport_drops_sampled"] = drops
        row["phase_diagnostics"] = {}
        for index, name in enumerate(PHASES):
            steps = np.flatnonzero(phase == index)
            if not len(steps):
                continue
            values = [physics[i] for i in steps]
            solved = [v["solved_error_mm"] for v in values if v["solved_error_mm"] is not None]
            row["phase_diagnostics"][name] = dict(
                steps=len(values), action_mae=np.abs(chosen[steps]-labels[steps]).mean(axis=0).tolist(),
                student_grip_mean=float(chosen[steps, -1].mean()), teacher_grip_mean=float(labels[steps, -1].mean()),
                requested_error_mm=float(np.median([v["requested_error_mm"] for v in values])),
                solved_error_mm=float(np.median(solved)) if solved else None,
                ik_rejected=sum(not v["ik_accepted"] for v in values),
                min_goal_error_mm=min(v["goal_error_mm"] for v in values),
                max_margin_mm=max(v["footprint_margin_mm"] for v in values),
            )
        if first_release:
            start = next(i for i, v in enumerate(physics) if v["time_s"] >= first_release[0])
            window = [v for v in physics[start:] if v["time_s"] - first_release[0] <= 2.]
            row["first_release_geometry"] = dict(
                previous=physics[start - 1] if start else None, first=window[0], end_window=window[-1],
                min_margin_mm=min(v["footprint_margin_mm"] for v in window),
                max_margin_mm=max(v["footprint_margin_mm"] for v in window),
                inside_samples=sum(v["footprint_margin_mm"] >= 0 for v in window),
            )
        row["final_geometry"] = physics[-1]
    return row, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "collect-wide", "screen", "remaining", "regression",
                                         "anchors", "paired", "carry-paired", "independent"))
    parser.add_argument("--teacher", required=True, type=Path)
    parser.add_argument("--student", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--first", type=int, default=29400)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--trace", action="store_true", help="Save paired observations and actions during evaluation")
    parser.add_argument("--geometry", action="store_true", help="Record TCP, contact and placement diagnostics")
    args = parser.parse_args()
    if args.first < 22000 or not 0 <= args.shard < args.shards or args.count < args.shards:
        parser.error("Use development seeds and nonempty shards")
    torch.set_num_threads(1)
    control, cal = setup(args)
    teacher = load_expert(args.teacher, control_digest(control))
    student = load_student(args.student)
    out = args.run_dir
    out.mkdir(parents=True, exist_ok=False)
    splits = {
        "collect": list(collection_cases(args.first, args.count)),
        "collect-wide": [(s, None) for s in range(args.first, args.first+args.count)],
        "screen": [*HOME, *DEVELOPMENT[:3]],
        "remaining": DEVELOPMENT[3:],
        "regression": [(s, None) for s in (28800, 28803, 28810, 28814, 28819, 28827)],
        "anchors": [*HOME, DEVELOPMENT[1], (28814, None), (29605, None)],
        "paired": [*HOME, *DEVELOPMENT, *((s, None) for s in range(29800, 29808)), (28814, None), (29605, None)],
        "carry-paired": [*HOME, *DEVELOPMENT, *((s, None) for s in range(29800, 29808)),
                         *((s, None) for s in range(30100, 30112)), (28814, None), (29605, None)],
        "independent": [(s, None) for s in range(args.first, args.first+args.count)],
    }
    episodes, records = [], []
    with closing(PairedEnv(policy_config_path=control, calibration=cal)) as env:
        for i, (seed, spawn) in enumerate(splits[args.mode]):
            if i % args.shards != args.shard:
                continue
            collecting = args.mode in ("collect", "collect-wide")
            cap = 300 if collecting else 750
            row, samples = evaluate_case(env, teacher, student, seed, spawn, cap, diagnostic=args.geometry)
            episodes.append(row)
            if collecting or args.trace:
                records.extend((seed, *step) for step in samples)
            save_json(out/f"episode_{seed}.json", row)
            print(seed, row["is_success"], row["carried"], row["released"], row["hold_s"], flush=True)
    if records:
        keys = ("episode", "obs", "expert", "label", "applied", "phase")
        with (out/"paired.npz").open("xb") as stream:
            np.savez_compressed(stream, **{k: np.asarray(v) for k, v in zip(keys, zip(*records), strict=True)})
    n = sum(r["obscured_steps"] for r in episodes)
    save_json(out/"summary.json", dict(episodes=episodes, counts={k: sum(r[k] for r in episodes)
              for k in (*MILESTONES, "premature_open", "reclose_after_release")},
              obscured_steps=n, obscured_mae=sum(r["obscured_error_sum"] for r in episodes)/n if n else None,
              student_sha256=digest(args.student), teacher_sha256=digest(args.teacher)))


if __name__ == "__main__":
    main()
