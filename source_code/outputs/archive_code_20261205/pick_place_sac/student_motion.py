"""Motion and camera diagnostics. Rendering uses a separate copy of the physics state."""

import argparse
from collections import Counter
from contextlib import closing, nullcontext
from copy import copy
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from .pipeline import control_digest
from .student_pilot import PairedEnv, PHASES, next_phase, run_case, save_json, setup
from .student_policy import load_student
from .train_expert import CENTER, load_expert
from .train_robust_expert import HOME


def stats(x):
    return dict(p50=float(np.median(x)), p95=float(np.percentile(x, 95)),
                p99=float(np.percentile(x, 99)), maximum=float(np.max(x)))


class Screen:
    def __init__(self, env, mode):
        from mujoco.viewer import launch_passive

        self.mode = mode
        self.model = copy(env.model)
        self.data = mujoco.MjData(self.model)
        self.started = None
        self.samples = []
        self.next = 0.
        mujoco.mj_copyData(self.data, self.model, env.data)
        self.viewer = launch_passive(self.model, self.data, show_left_ui=False, show_right_ui=False)
        with self.viewer.lock():
            self.viewer.opt.geomgroup[4] = 1
            self.viewer.cam.lookat[:] = env._base_to_world(np.array([.29, 0., .045]))
            self.viewer.cam.distance, self.viewer.cam.azimuth, self.viewer.cam.elevation = .74, 140, -25

    def sample(self, env):
        if not self.viewer.is_running():
            raise InterruptedError("Viewer window closed before verdict")
        t = env.data.time
        if self.mode == "substep" and t < self.next-1e-9:
            return
        if self.started is None:
            self.started = time.perf_counter()
        delay = self.started + t - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        with self.viewer.lock():
            mujoco.mj_copyData(self.data, self.model, env.data)
        self.viewer.sync(state_only=True)
        self.samples.append((t, time.perf_counter()-self.started))
        self.next += 1/60


def instrument(env, screen=None):
    values = []
    decisions = []
    index = env.controller.qvel_index
    phase = 0

    def substep():
        values.append((env.data.time, phase, *env.controller.joint_positions(),
                       *env.data.qvel[index], *env.data.qacc[index]))
        if screen and screen.mode == "substep":
            screen.sample(env)

    def decision(env, info, label, done):
        nonlocal phase
        if screen and (screen.mode == "decision" or not decisions):
            screen.sample(env)
        if "command" in info:
            command = info["command"]
            decisions.append((info["physics_time_s"], phase, command["accepted"], command["motion_scale"],
                              command["ik_residual_m"], *command["targets_rad"], *info["robot_qpos_rad"]))
            if label != last_phase[0] or done:
                print(f't={env.data.time:.3f}s {label} hold={info["held_s"]:.3f}s '
                      f'is_success={info["is_success"]}', flush=True)
                last_phase[0] = label
        phase = next_phase(info)

    last_phase = [None]
    env.on_substep = substep
    return values, decisions, decision


def summarize(steps, ticks, rows, events, screen, scales):
    act = np.stack([x[3] for x in rows])
    phase = np.asarray([x[4] for x in rows])
    obs = np.stack([x[0] for x in rows])
    targets = steps[:, 5:11]
    delta = np.abs(np.diff(act, axis=0))
    jump = np.abs(np.diff(targets, axis=0))
    vel = np.abs(ticks[:,8:14])
    acc = np.abs(ticks[:,14:20])
    result = dict(decisions=len(act), substeps=len(ticks), motion_scales=Counter(map(str,steps[:,3])),
                  action_delta=[stats(d) for d in delta.T], joint_target_delta_rad=[stats(d) for d in jump.T],
                  joint_velocity_rad_s=[stats(d) for d in vel.T], joint_accel_rad_s2=[stats(d) for d in acc.T],
                  peak_delta_vs_rate_limit=(jump.max(axis=0)/scales).tolist(),
                  saturation_095_by_axis=(np.abs(act) >= .95).mean(axis=0).tolist(),
                  ik_residual_m_accepted=stats(steps[steps[:,2]==1,4]),
                  largest_arm_target_events=[], detector_failure=Counter(r[2] for r in events if not r[1]),
                  center_ray_blocker=Counter(r[3] for r in events if not r[1]), sensor_by_phase={})
    peak = np.max(jump[:, :5], axis=1)
    for i in np.argsort(peak)[-6:][::-1]:
        result["largest_arm_target_events"].append(dict(time_s=float(steps[i+1,0]),
            phase=PHASES[phase[i+1]], max_arm_target_delta_rad=float(peak[i]),
            axis=int(jump[i,:5].argmax()), input_action_delta=delta[i].tolist(),
            ik_scale=float(steps[i+1,3]), residual_m=float(steps[i+1,4])))
    for i, name in enumerate(PHASES):
        part = obs[phase==i,30]
        result["sensor_by_phase"][name] = dict(n=len(part), n_valid=int(part.sum()))
    missing = obs[:,30] < .5
    edges = np.flatnonzero(np.diff(np.r_[False, missing, False]))
    result["missing_run_seconds"] = ((edges[1::2]-edges[::2])*.04).tolist()
    if screen:
        screen = np.asarray(screen.samples)
        result["screen_wall_interval_s"] = stats(np.diff(screen[:,1]))
        result["screen_physics_interval_s"] = stats(np.diff(screen[:,0]))
        result["screen_sync_count"] = len(screen)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--student", type=Path)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, nargs="+", required=True)
    parser.add_argument("--central", action="store_true",
                        help="Use the fixed central or matching central-neighbor benchmark pose")
    parser.add_argument("--viewer", choices=("decision", "substep"))
    parser.add_argument("--keep-open", action="store_true")
    args = parser.parse_args()
    if min(args.seed) < 22000:
        parser.error("Use a development seed")
    torch.set_num_threads(1)
    control, cal = setup(args)
    teacher = load_expert(args.teacher, control_digest(control))
    student = load_student(args.student) if args.student else None
    out = args.run_dir
    out.mkdir(parents=True, exist_ok=False)
    reports = []
    fixed = dict(HOME)
    with closing(PairedEnv(audit=True, policy_config_path=control, calibration=cal)) as env:
        for seed in args.seed:
            screen = Screen(env, args.viewer) if args.viewer else None
            with (screen.viewer if screen else nullcontext()):
                ticks, decisions, frame = instrument(env, screen)
                spawn = fixed.get(seed, CENTER) if args.central else None
                row, data = run_case(env, teacher, seed, spawn,
                                     student=student, frame=frame)
                steps = np.asarray(decisions)
                ticks = np.asarray(ticks)
                diag = summarize(steps, ticks, data, env.detector.events, screen, env.controller.max_step)
                with (out/f"{seed}.npz").open("xb") as stream:
                    np.savez_compressed(stream, ticks=ticks, decisions=steps,
                        obs=np.stack([x[0] for x in data]), expert=np.stack([x[1] for x in data]),
                        action=np.stack([x[3] for x in data]),
                        video_sync=np.asarray(screen.samples) if screen else np.empty((0,2)))
                reports.append(dict(row, **diag))
                with (out/f"{seed}_detector.json").open("x", encoding="utf-8") as stream:
                    json.dump(env.detector.events, stream)
                if screen and args.keep_open:
                    while screen.viewer.is_running():
                        time.sleep(.05)
    save_json(out/"motion.json", reports)


if __name__ == "__main__":
    main()
