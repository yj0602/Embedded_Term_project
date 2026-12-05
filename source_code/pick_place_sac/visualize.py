"""Watch a saved SAC policy in the MuJoCo passive viewer. Simulation only, with no robot I/O.

Keys in the viewer: Space pause, R restart, N next episode, Up/Down playback speed.
"""

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time

import mujoco
import numpy as np

from .diagnose_grasp import TRIALS
from .grasp_curriculum import GraspCurriculumEnv
from .grasp_measurement import measure
from .inference import SACInference
from .pipeline import SOURCE_ROOT, FixedSpawn, control_digest, load_config, write_json
from .policy_env import PolicyPickPlaceEnv


DEFAULT_FIXED_SPAWN = [0.300, 0.0, 0.0]
ARCHIVE = SOURCE_ROOT / "experiments" / "rl_training_20261201"
PRESETS = {name: ARCHIVE / name / "policy_best.zip" for name in ("basic", "shaped")}
SPEED_LIMITS = (0.05, 16.0)
KEY_UP, KEY_DOWN = 265, 264


class Selection:
    """A policy archive together with the profile and run record saved beside it."""

    def __init__(self, policy, *, profile=None):
        self.policy = Path(policy).resolve()
        if not self.policy.is_file():
            raise FileNotFoundError(f"Policy archive not found: {self.policy}")
        # Checkpoints sit one folder below their run record.
        folders = (self.policy.parent, self.policy.parent.parent)
        self.folder = next((f for f in folders if (f / "policy_control.yaml").is_file()), None)
        if profile is None and self.folder is None:
            raise FileNotFoundError(f"No policy_control.yaml beside {self.policy}. Pass --policy-config")
        self.profile = Path(profile).resolve() if profile else self.folder / "policy_control.yaml"
        record = None if self.folder is None else self.folder / "run.json"
        self.run = json.loads(record.read_text(encoding="utf-8")) if record and record.is_file() else {}
        curriculum = None if self.folder is None else self.folder / "grasp_curriculum.yaml"
        self.curriculum = curriculum if curriculum and curriculum.is_file() else None

    def load(self):
        policy = SACInference(self.policy)
        policy.verify_control_profile(control_digest(self.profile))
        return policy

    @property
    def fixed_spawn(self):
        return self.run.get("fixed_spawn") or DEFAULT_FIXED_SPAWN


def find_policies(root=SOURCE_ROOT):
    """Archives with a saved control profile, newest first."""
    found = []
    for base in ("experiments", "examples", "outputs"):
        for path in (root / base).rglob("*.zip") if (root / base).is_dir() else ():
            try:
                found.append(Selection(path))
            except FileNotFoundError:
                continue
    return sorted(found, key=lambda item: item.policy.stat().st_mtime, reverse=True)


class PolicySource:
    label = "SAC"

    def __init__(self, policy):
        self.policy = policy

    def reset(self, env):
        pass

    def action(self, obs, env):
        return self.policy.predict(obs)


class ScriptedReference:
    """The scripted success diagnostic, shown through the same 6D action interface."""

    label = "SCRIPTED DIAGNOSTIC (not a learned policy)"

    def __init__(self, trial):
        from .diagnose_policy_task import reference_commands

        self.targets, _, self.result = reference_commands(trial)

    def reset(self, env):
        self.pose = mujoco.MjData(env.model)

    def action(self, obs, env):
        from .diagnose_policy_task import reference_action

        tick = min(round(env.data.time / env.model.opt.timestep) + env._control_ticks - 1, len(self.targets) - 1)
        action, _ = reference_action(env, self.pose, self.targets[tick])
        return np.clip(action, -1, 1).astype(np.float32)


class Monitor:
    """Turn the info of each step into console lines, overlay text and a trajectory row."""

    EVENTS = ("grasped", "lifted", "carried", "placed", "released")

    def __init__(self, env, geometry, *, interval_s):
        self.env, self.geometry, self.interval_s = env, geometry, interval_s

    def reset(self, info):
        self.initial_xy = np.asarray(info["initial_spawn"][:2])
        self.steps = self.rejected = self.collided = self.bilateral_steps = 0
        self.max_clearance = 0.0
        self.closest = float("inf")
        self.next_print = 0.0
        self.active = {"collision": False, "ik": False, "grip": False}
        self.seen = set()
        self.row = None

    def _edge(self, key, value):
        changed = value and not self.active[key]
        self.active[key] = value
        return changed

    def update(self, action, info):
        self.steps += 1
        m = measure(self.env, self.initial_xy, self.geometry, info)
        rejected, collided = bool(info["commands_rejected"]), bool(info["interference"])
        self.rejected += rejected
        self.collided += collided
        self.bilateral_steps += m.bilateral
        self.max_clearance = max(self.max_clearance, m.clearance)
        self.closest = min(self.closest, m.pregrasp_distance)
        placement = info["placement"]
        t = info["physics_time_s"]
        self.row = {
            "time_s": t,
            **{f"tcp_{axis}_m": float(v) for axis, v in zip("xyz", info["tcp_xyz_m"])},
            **{f"cube_{axis}_m": float(v) for axis, v in zip("xyz", placement["cube_center_m"])},
            "pregrasp_distance_m": m.pregrasp_distance, "grasp_distance_m": m.grasp_distance,
            "tilt_deg": float(np.rad2deg(m.tilt)), "yaw_error_deg": float(np.rad2deg(m.yaw_error)),
            "gripper_actual_rad": m.opening, "gripper_target_rad": float(info["command"]["targets_rad"][-1]),
            "cube_clearance_m": m.clearance, "cube_shift_m": m.cube_shift,
            "fixed_force_n": placement["fixed_n"], "moving_force_n": placement["moving_n"],
            "bilateral": m.bilateral, "airborne": m.airborne, "ik_rejected": rejected, "collision": collided,
            "interference": "|".join("/".join(pair) for pair in info["interference"]),
            **{key: bool(info[key]) for key in self.EVENTS}, "success": bool(info["is_success"]),
            **{f"action_{i}": float(v) for i, v in enumerate(action)},
        }
        lines = []
        if self._edge("grip", m.bilateral):
            lines.append(f"[{t:6.2f}s] >> both jaws touch the cube")
        if self._edge("collision", collided):
            lines.append(f"[{t:6.2f}s] !! collision: {self.row['interference']}")
        if self._edge("ik", rejected):
            lines.append(f"[{t:6.2f}s] !! IK rejected (residual {1e3 * info['command']['ik_residual_m']:.1f} mm)")
        for key in self.EVENTS:
            if info[key] and key not in self.seen:
                self.seen.add(key)
                lines.append(f"[{t:6.2f}s] ** {key.upper()}")
        if t >= self.next_print - 1e-9:
            self.next_print = t + self.interval_s
            lines.append(self.console_line())
        return lines

    def console_line(self):
        r = self.row
        return (
            f"[{r['time_s']:6.2f}s] TCP ({r['tcp_x_m']:+.3f},{r['tcp_y_m']:+.3f},{r['tcp_z_m']:+.3f})m "
            f"pre {1e3 * r['pregrasp_distance_m']:5.1f}mm tilt {r['tilt_deg']:5.1f}deg "
            f"grip {r['gripper_actual_rad']:.3f}->{r['gripper_target_rad']:.3f}rad "
            f"bilateral={'Y' if r['bilateral'] else 'n'} lift {1e3 * r['cube_clearance_m']:5.1f}mm "
            f"IK={'REJECT' if r['ik_rejected'] else 'ok'} collision={'YES' if r['collision'] else 'no'}"
        )

    def caption(self):
        r = self.row
        marks = [key for key in self.EVENTS if r[key]]
        return (
            f"{r['time_s']:5.2f}s  pre {1e3 * r['pregrasp_distance_m']:.0f}mm  grip {r['gripper_actual_rad']:.2f}rad  "
            f"lift {1e3 * r['cube_clearance_m']:.0f}mm  IK {'X' if r['ik_rejected'] else 'ok'}  "
            f"col {'X' if r['collision'] else '-'}  {marks[-1] if marks else ''}"
        )

    def overlay(self, title):
        if self.row is None:
            return "", title
        r = self.row
        names = ("", "time", "TCP xyz [m]", "pregrasp / tilt", "gripper actual / target", "both jaws",
                 "cube lift", "IK rejected", "collision", "milestones", "success")
        values = (
            title, f"{r['time_s']:.2f} s", f"{r['tcp_x_m']:+.3f} {r['tcp_y_m']:+.3f} {r['tcp_z_m']:+.3f}",
            f"{1e3 * r['pregrasp_distance_m']:.1f} mm / {r['tilt_deg']:.0f} deg",
            f"{r['gripper_actual_rad']:.3f} / {r['gripper_target_rad']:.3f} rad", "YES" if r["bilateral"] else "no",
            f"{1e3 * r['cube_clearance_m']:.1f} mm",
            f"{'YES' if r['ik_rejected'] else 'no'} ({self.rejected / self.steps:.0%})",
            f"{'YES' if r['collision'] else 'no'} ({self.collided / self.steps:.0%})",
            " ".join(key for key in self.EVENTS if r[key]) or "-", "YES" if r["success"] else "no",
        )
        return "\n".join(names), "\n".join(values)

    def summary(self, info, *, seed, interrupted):
        return {
            "seed": seed, "interrupted": interrupted, "success": bool(info.get("is_success", False)),
            "end_reason": info.get("stage_end") or info.get("end_reason", ""),
            "physics_time_s": info["physics_time_s"], "steps": self.steps,
            "initial_xy_m": self.initial_xy.tolist(), "closest_pregrasp_m": self.closest if self.steps else None,
            "bilateral_steps": self.bilateral_steps, "max_cube_lift_m": self.max_clearance,
            "ik_rejection_rate": self.rejected / max(1, self.steps), "collision_rate": self.collided / max(1, self.steps),
            **{key: key in self.seen for key in self.EVENTS},
        }


class VideoRecorder:
    """Simulation-time MP4. OpenCV writes to an ASCII path before copying the result."""

    def __init__(self, path, fps, speed):
        import cv2

        self.cv2, self.path = cv2, Path(path)
        self.period_s = speed / fps
        self.tmp = tempfile.TemporaryDirectory()
        self.temp_file = Path(self.tmp.name) / "video.mp4"
        self.writer = cv2.VideoWriter(str(self.temp_file), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 480))
        if not self.writer.isOpened():
            self.tmp.cleanup()
            raise RuntimeError("Could not open MP4 writer")
        self.frames = 0

    def reset(self):
        self.next_time = 0.0

    def capture(self, env, caption):
        if env.data.time < self.next_time - 1e-9:
            return
        self.next_time += self.period_s
        image = np.hstack([env.render_camera(name) for name in ("top_view", "front_view")])
        image = self.cv2.cvtColor(image, self.cv2.COLOR_RGB2BGR)
        for color, width in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            self.cv2.putText(image, caption, (10, 24), self.cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, width, self.cv2.LINE_AA)
        self.writer.write(image)
        self.frames += 1

    def close(self):
        self.writer.release()
        try:
            if self.frames:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.temp_file, self.path)
                print(f"MP4 saved: {self.path.resolve()} ({self.frames} frames)", flush=True)
        finally:
            self.tmp.cleanup()


class Playback:
    """Keyboard state shared with the viewer thread."""

    def __init__(self, speed):
        self.speed = float(np.clip(speed, *SPEED_LIMITS))
        self.paused = False
        self.request = None

    def key(self, code):
        if code == ord(" "):
            self.paused = not self.paused
        elif code == ord("R"):
            self.request = "restart"
        elif code == ord("N"):
            self.request = "next"
        elif code in (KEY_UP, KEY_DOWN):
            self.speed = float(np.clip(self.speed * (2 if code == KEY_UP else 0.5), *SPEED_LIMITS))

    def take(self):
        request, self.request = self.request, None
        return request


class NoViewer:
    """Headless stand-in so playback, logging and recording share one loop."""

    def is_running(self):
        return True

    def sync(self):
        pass

    def set_texts(self, texts):
        pass

    def close(self):
        pass


class OverlayViewer:
    """Passive viewer whose status text is updated off the simulation thread.

    Handle.set_texts waits for a rendered frame, which would stall playback.
    """

    def __init__(self, handle):
        self.handle = handle
        self.pending = None
        self.wake = threading.Event()
        self.closing = False
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def _write(self):
        while True:
            self.wake.wait()
            self.wake.clear()
            if self.closing or not self.handle.is_running():
                return
            self.handle.set_texts(self.pending)

    def set_texts(self, texts):
        self.pending = texts
        self.wake.set()

    def is_running(self):
        return self.handle.is_running()

    def sync(self):
        self.handle.sync()

    def close(self):
        self.closing = True
        self.wake.set()
        self.thread.join(timeout=1.0)
        self.handle.close()


def open_viewer(env, playback, camera):
    import mujoco.viewer

    viewer = mujoco.viewer.launch_passive(env.model, env.data, key_callback=playback.key,
                                          show_left_ui=False, show_right_ui=False)
    with viewer.lock():
        viewer.opt.geomgroup[4] = 1
        if camera == "free":
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = env._base_to_world(np.array([0.28, 0.0, 0.05]))
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.75, 140, -25
        else:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = env.model.camera(camera).id
    return OverlayViewer(viewer)


def show_overlay(viewer, monitor, title):
    names, values = monitor.overlay(title)
    viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_TOPLEFT, names, values))


def play_episode(env, source, monitor, viewer, playback, *, seed, recorder=None, rows=None, realtime=True,
                 max_time_s=None, out=print, frame_s=1 / 60):
    """Run one deterministic episode. Returns (summary, 'done'|'closed'|'restart'|'next')."""
    raw = env.unwrapped
    obs, info = env.reset(seed=seed)
    source.reset(raw)
    monitor.reset(info)
    if recorder:
        recorder.reset()
    done = False
    outcome = "done"
    sim_anchor, wall_anchor, speed = 0.0, time.perf_counter(), playback.speed
    last_frame = 0.0
    pause_visible = False
    while not done:
        if not viewer.is_running():
            outcome = "closed"
            break
        request = playback.take()
        # A reset issued by the viewer itself rewinds the clock and invalidates this rollout.
        if request or raw.data.time + 1e-9 < info["physics_time_s"]:
            outcome = request or "restart"
            break
        if playback.paused:
            if not pause_visible:
                show_overlay(viewer, monitor, f"PAUSED at {raw.data.time:.2f} s (Space to resume)")
                pause_visible = True
            viewer.sync()
            raw.data.xfrc_applied[:] = 0.0
            time.sleep(0.02)
            sim_anchor, wall_anchor = raw.data.time, time.perf_counter()
            continue
        action = source.action(obs, raw)
        obs, _, terminated, truncated, info = env.step(action)
        for line in monitor.update(action, info):
            out(line)
        if rows is not None:
            rows.append({"seed": seed, **monitor.row})
        if recorder:
            recorder.capture(raw, f"{source.label.split()[0]} seed {seed}  {monitor.caption()}")
        done = terminated or truncated or (max_time_s is not None and info["physics_time_s"] >= max_time_s - 1e-9)
        now = time.perf_counter()
        if done or pause_visible or now - last_frame >= frame_s:
            show_overlay(viewer, monitor, f"{source.label}  x{playback.speed:g}")
            pause_visible = False
            viewer.sync()
            # Mouse perturbation would silently change the deterministic rollout.
            raw.data.xfrc_applied[:] = 0.0
            last_frame = now
        if realtime:
            if speed != playback.speed:
                speed, sim_anchor, wall_anchor = playback.speed, raw.data.time, now
                out(f"playback speed x{speed:g}")
            lag = (raw.data.time - sim_anchor) / speed - (time.perf_counter() - wall_anchor)
            if lag > 0:
                time.sleep(lag)
    return monitor.summary(info, seed=seed, interrupted=outcome != "done"), outcome


def build_environment(selection, *, spawn, stage, trial, profile, render_mode):
    raw = PolicyPickPlaceEnv(reward_mode="shaped" if stage is not None else "basic",
                             policy_config_path=profile, render_mode=render_mode)
    if stage is not None:
        return GraspCurriculumEnv(raw, stage, load_config(selection.curriculum))
    if trial is not None:
        return FixedSpawn(raw, trial.spawn)
    if spawn == "fixed":
        return FixedSpawn(raw, selection.fixed_spawn)
    return raw


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preset", choices=PRESETS, help="stored 40,000-step policy")
    group.add_argument("--policy", type=Path, help="policy ZIP. Its run settings are located automatically")
    group.add_argument("--run-dir", type=Path, help="run folder with policy_best.zip or policy_final.zip")
    group.add_argument("--diagnostic", choices=[t.name for t in TRIALS], nargs="?", const="central",
                       help="play the scripted success diagnostic instead of a policy")
    group.add_argument("--list", action="store_true", help="list playable archives and exit")
    parser.add_argument("--policy-config", type=Path, help="control profile when none is stored beside the ZIP")
    parser.add_argument("--spawn", choices=("fixed", "random"), default="fixed")
    parser.add_argument("--stage", type=int, choices=range(1, 7), help="use a grasp curriculum stage and its stop conditions")
    parser.add_argument("--seed", type=int, default=22000)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--max-time", type=float, help="stop each episode after this simulated time [s]")
    parser.add_argument("--camera", choices=("free", "top_view", "front_view"), default="free")
    parser.add_argument("--print-interval", type=float, default=0.5)
    parser.add_argument("--record", type=Path, help="write an MP4")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--log", type=Path, help="write the trajectory CSV")
    parser.add_argument("--summary", type=Path, help="write the episode summaries as JSON")
    parser.add_argument("--headless", action="store_true", help="no window and no real-time pacing")
    parser.add_argument("--hold", action="store_true", help="keep the window open after the last episode")
    args = parser.parse_args(argv)
    if args.episodes < 1 or args.seed < 0 or args.speed <= 0 or args.fps < 1 or args.print_interval <= 0:
        parser.error("episodes, speed, fps and print interval must be positive, and seed nonnegative")
    if args.max_time is not None and args.max_time <= 0:
        parser.error("--max-time must be positive")
    if args.diagnostic and (args.stage or args.spawn == "random"):
        parser.error("--diagnostic uses its own fixed spawn")
    for path in (args.record, args.log, args.summary):
        if path is not None and path.exists():
            parser.error(f"Output already exists: {path}")
    return args, parser


def select(args, parser):
    policy = args.policy or (PRESETS[args.preset] if args.preset else None)
    if args.run_dir:
        names = ("policy_best.zip", "policy_final.zip", "policy_interrupted.zip")
        policy = next((args.run_dir / n for n in names if (args.run_dir / n).is_file()), args.run_dir / names[0])
    try:
        selection = Selection(policy, profile=args.policy_config)
    except FileNotFoundError as error:
        parser.error(str(error))
    if args.stage and selection.curriculum is None:
        parser.error("--stage needs a run folder with grasp_curriculum.yaml")
    return selection


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    args, parser = parse_args(argv)
    if args.list:
        for item in find_policies():
            print(f"{item.policy.relative_to(SOURCE_ROOT)}  [{item.run.get('reward_mode', 'no run.json')}]")
        return 0
    import torch

    torch.set_num_threads(1)
    trial = selection = None
    if args.diagnostic:
        trial = next(t for t in TRIALS if t.name == args.diagnostic)
        profile = args.policy_config or SOURCE_ROOT / "policy_control_training.yaml"
        print(f"Preparing the scripted diagnostic '{trial.name}'...", flush=True)
        source = ScriptedReference(trial)
        placement = trial.spawn
    else:
        selection = select(args, parser)
        profile = selection.profile
        source = PolicySource(selection.load())
        placement = f"stage {args.stage}" if args.stage else args.spawn
        print(f"Policy: {selection.policy} ({source.policy.model.num_timesteps:,} training steps)\n"
              f"Profile: {profile}", flush=True)
    print(f"Mode: {source.label} | spawn: {placement} | deterministic | simulation only", flush=True)
    geometry_file = selection.curriculum if selection and selection.curriculum else SOURCE_ROOT / "grasp_curriculum.yaml"
    geometry = load_config(geometry_file)["geometry"]
    env = build_environment(selection, spawn=args.spawn, stage=args.stage, trial=trial, profile=profile,
                            render_mode="rgb_array" if args.record else None)
    raw = env.unwrapped
    print(f"Control period: {raw.control_period_s * 1000:g} ms", flush=True)
    playback = Playback(args.speed)
    monitor = Monitor(raw, geometry, interval_s=args.print_interval)
    recorder = viewer = None
    summaries, rows = [], []
    outcome = "done"
    try:
        recorder = VideoRecorder(args.record, args.fps, args.speed) if args.record else None
        env.reset(seed=args.seed)
        viewer = NoViewer() if args.headless else open_viewer(raw, playback, args.camera)
        index = 0
        while index < args.episodes and outcome != "closed":
            seed = args.seed + index
            print(f"--- episode {index + 1}/{args.episodes}, seed {seed} ---", flush=True)
            summary, outcome = play_episode(
                env, source, monitor, viewer, playback, seed=seed, recorder=recorder,
                rows=rows if args.log else None, realtime=not args.headless, max_time_s=args.max_time,
                out=lambda line: print(line, flush=True),
            )
            if outcome == "restart":
                print("restart", flush=True)
                continue
            summaries.append(summary)
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            index += 1
        if args.hold and not args.headless and outcome != "closed":
            last = summaries[-1]
            reason = last["end_reason"] or outcome
            show_overlay(viewer, monitor, f"FINISHED at {last['physics_time_s']:.2f} s ({reason})")
            print("Playback finished. Close the window or press Ctrl+C.", flush=True)
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.03)
    except KeyboardInterrupt:
        print("Stopped by Ctrl+C", flush=True)
    finally:
        if viewer is not None:
            viewer.close()
        if recorder is not None:
            recorder.close()
        env.close()
        if args.log and rows:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            with args.log.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
        if args.summary:
            args.summary.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.summary, summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
