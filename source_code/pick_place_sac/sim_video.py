"""Simulation test video of a sensor36 policy, in the format TERM_PROJECT.pdf 1.4 asks for.

Ten trials (or any seed list) in one MP4: every trial from reset to its end at real simulation speed (one frame per
40 ms control period at 25 fps, no cuts inside a trial), with the trial number, Seed and elapsed simulation time in
a header bar on every frame; the top camera, a fixed side view (lift height, release) and the wrist camera (inset); a short card between trials (start placement), the result card after each trial, and at the end the
success / end reason of every trial and the success rate. The start placement, result and end reason of each trial
are also written next to the video (.json, .csv). Same rollout as the evaluation (`sensor36.rollout`): deterministic
policy, `env.reset(seed=seed)`.

Run from source_code:
  python -m pick_place_sac.sim_video --policy policies/sensor36_widedag_sac/policy.zip \
      --control policies/sensor36_widedag_sac/policy_control.yaml \
      --calibration policies/sensor36_widedag_sac/calibration.json --seeds 36000-36009 --out outputs/video/dev.mp4
Official Seeds 0-9 need --official (final evaluation only).
--servo adds the measured real-robot servo response (real_servo.py: joint response lag, deadband, lift sag;
"0.04:6:0:1.3:1" is the fit to C's 12/19 log). It is a fixed condition without randomness, so a Seed always gives
the same trial; without --official the default "0:0:0" leaves the env as trained. The condition is shown on every
card and saved in the .json.
Official condition (team decision 12/19): --official always uses the real servo model OFFICIAL_SERVO
(= real_servo.LOG_FIT, C's 12/19 measurement with servo P 32); another --servo is refused.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .real_servo import LOG_FIT, attach as attach_servo, parse_condition
from .sensor36 import CONTRACT, make_env

WIDTH, HEIGHT, BAR = 1280, 544, 64   # two 640x480 views under a 64-pixel header bar
OFFICIAL_SERVO = LOG_FIT   # the official simulation condition, fixed by the team on 12/19
FLAG_NAMES = (("steady_grasp", "grasp"), ("lifted", "lift"), ("carried", "carry"), ("placed", "place"),
              ("released", "release"), ("is_success", "hold 2 s"))


def servo_condition(official, requested=None):
    """The servo condition to record: the fixed OFFICIAL_SERVO for official videos, else as requested (default none)."""
    if official:
        if requested not in (None, OFFICIAL_SERVO):
            raise ValueError(f"--official uses the fixed servo condition {OFFICIAL_SERVO}")
        return OFFICIAL_SERVO
    return "0:0:0" if requested is None else requested


def parse_seeds(text):
    if "-" in text:
        first, last = map(int, text.split("-"))
        return list(range(first, last + 1))
    return [int(s) for s in text.split(",")]


class Video:
    """MP4 through OpenCV. OpenCV needs an ASCII path, so it writes to a temporary file and copies it."""

    def __init__(self, path, fps):
        import cv2

        self.cv2, self.path, self.fps = cv2, Path(path), fps
        self.tmp = tempfile.TemporaryDirectory()
        self.temp_file = Path(self.tmp.name) / "video.mp4"
        self.writer = cv2.VideoWriter(str(self.temp_file), cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH, HEIGHT))
        if not self.writer.isOpened():
            self.tmp.cleanup()
            raise RuntimeError("Could not open the MP4 writer")
        self.frames = 0

    def text(self, image, lines, origin=(10, 24), scale=.55, step=22, colors=None):
        cv2 = self.cv2
        for i, line in enumerate(lines):
            color = (colors or {}).get(i, (255, 255, 255))
            position = (origin[0], origin[1] + i * step)
            cv2.putText(image, line, position, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(image, line, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    def side_camera(self, env):
        """Fixed side view of the start-to-target area, set once per trial (robot on the left)."""
        import mujoco

        rotation = env._base_rotation()
        _, center, _, _, _ = env._geometry()
        cube = env.data.geom_xpos[env._cube].copy()
        target = cube + rotation @ (np.array([*env.target_center_xy_m, center[2]]) - center)
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = (cube + target) / 2
        camera.distance, camera.elevation = .45, -15
        camera.azimuth = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0])) + 90
        self.camera = camera

    def scene(self, env):
        import mujoco

        top = env.render_camera("top_view")
        wrist = env.render_camera("front_view")
        option = mujoco.MjvOption()
        option.geomgroup[4] = 1
        env._renderer.update_scene(env.data, camera=self.camera, scene_option=option)
        side = env._renderer.render().copy()
        side[480 - 166:480 - 6, 640 - 219:640 - 6] = self.cv2.resize(wrist, (213, 160))
        image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        image[BAR:] = np.hstack([top, side])
        return self.cv2.cvtColor(image, self.cv2.COLOR_RGB2BGR)

    def card(self, lines, colors=None, scale=.75, step=34):
        image = np.full((HEIGHT, WIDTH, 3), 32, np.uint8)
        self.text(image, lines, (40, 60), scale, step, colors)
        return image

    def write(self, image, seconds=None):
        for _ in range(1 if seconds is None else max(1, round(seconds * self.fps))):
            self.writer.write(image)
            self.frames += 1

    def close(self):
        self.writer.release()
        try:
            if self.frames:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.temp_file, self.path)
        finally:
            self.tmp.cleanup()


def start_placement(env):
    _, center, _, cube_yaw, _ = env._geometry()
    return dict(x_m=round(float(center[0]), 4), y_m=round(float(center[1]), 4), yaw_deg=round(math.degrees(cube_yaw), 1))


def placement_text(p):
    return f"cube x {p['x_m']:.3f} m  y {p['y_m']:+.3f} m  yaw {p['yaw_deg']:+.1f} deg"


def record(model, env, video, trial, total, seed, title, note=""):
    obs, info = env.reset(seed=seed)
    place = start_placement(env)
    video.side_camera(env)
    video.write(video.card([f"Trial {trial} / {total}    Seed {seed}", f"Start: {placement_text(place)}",
                            f"Target: square 50 mm at (0.390, 0.000)    Policy: {title}", note]), seconds=1.5)
    flags = dict.fromkeys(name for name, _ in FLAG_NAMES)

    def frame(status):
        image = video.scene(env)
        done = " > ".join(label for name, label in FLAG_NAMES if flags[name])
        video.text(image, [f"Trial {trial}/{total}    Seed {seed}    t = {env.data.time:6.2f} s    {status}",
                           f"Start: {placement_text(place)}    Stages: {done or '-'}"], origin=(10, 24), scale=.6, step=26)
        video.text(image, ["top camera"], origin=(10, BAR + 470), scale=.45)
        video.text(image, ["side view (wrist camera inset)"], origin=(650, BAR + 20), scale=.45)
        return image

    video.write(frame("running"))
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(action)
        for name in flags:
            flags[name] = flags[name] or bool(info[name])
        if term or trunc:
            break
        video.write(frame("running"))
    success = bool(info["is_success"])
    result = dict(trial=trial, seed=seed, start=place, success=success, end_reason=str(info["end_reason"]),
                  time_s=round(float(env.data.time), 2), **{name: bool(flags[name]) for name, _ in FLAG_NAMES})
    last = frame(f"END: {'SUCCESS' if success else 'FAIL'} ({result['end_reason']}, {result['time_s']:.2f} s)")
    video.write(last)
    video.write(last, seconds=1.5)   # hold the last frame (between trials, not inside one)
    return result


def summary_card(video, results, title, note=""):
    n, ok = len(results), sum(r["success"] for r in results)
    lines = [f"Results  ({title})", "trial  seed   start (x, y, yaw)                 result    end reason    time"]
    colors = {}
    for i, r in enumerate(results):
        p = r["start"]
        lines.append(f"{r['trial']:>4}  {r['seed']:>5}   ({p['x_m']:.3f}, {p['y_m']:+.3f}, {p['yaw_deg']:+6.1f})   "
                     f"{'SUCCESS' if r['success'] else 'FAIL   '}   {r['end_reason']:<12}  {r['time_s']:5.2f} s")
        colors[i + 2] = (120, 230, 120) if r["success"] else (110, 110, 255)
    lines.append(f"Success rate: {ok} / {n}  ({100 * ok / n:.0f} %)")
    if note:
        lines.append(note)
    return video.card(lines, colors, scale=.6, step=30)


def main():
    import torch
    from stable_baselines3 import SAC

    torch.set_num_threads(1)   # one thread: the policy is tiny, and more threads only fight other simulations
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--seeds", default="36000-36009", help="first-last or a comma list")
    parser.add_argument("--official", action="store_true", help="allow official Seeds 0-9 (final evaluation only)")
    parser.add_argument("--title", help="policy name shown in the video (default: the policy folder name)")
    parser.add_argument("--servo",
                        help="real servo condition lag_s:deadband_ticks:sag_rad[:response[:gravity_sag]] "
                             f"(default: {OFFICIAL_SERVO}, fitted to the real robot, with --official; 0:0:0 = none "
                             "otherwise)")
    parser.add_argument("--out", type=Path, required=True, help="output .mp4; .json and .csv are written beside it")
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)
    if any(seed < 10 for seed in seeds) and not args.official:
        parser.error("Official Seeds 0-9 need --official (final evaluation only)")
    try:
        args.servo = servo_condition(args.official, args.servo)
        servo = parse_condition(args.servo)
    except ValueError as error:
        parser.error(str(error))
    model = SAC.load(args.policy, device="cpu")
    if getattr(model, "sensor36_contract", None) != CONTRACT:
        parser.error("Not a sensor36 policy")
    title = args.title or args.policy.resolve().parent.name
    note = (f"Real servo model {args.servo}: dead time {1000 * servo['lag_s']:.0f} ms, deadband {servo['deadband_ticks']} "
            f"ticks, response x{servo['response_scale']:g}, lift sag x{servo['sag_scale']:g}"
            if any(servo.values()) else "Servo: as simulated (no real servo model)")
    env = make_env(args.control, args.calibration)
    attach_servo(env, args.servo)
    env.render_mode = "rgb_array"
    fps = round(1 / env.control_period_s)
    video = Video(args.out, fps)
    results = []
    try:
        for trial, seed in enumerate(seeds, 1):
            results.append(record(model, env, video, trial, len(seeds), seed, title, note))
            r = results[-1]
            print(f"trial {trial} seed {seed} {'SUCCESS' if r['success'] else 'FAIL'} {r['end_reason']} {r['time_s']} s", flush=True)
        video.write(summary_card(video, results, title, note), seconds=8)
    finally:
        video.close()
        env.close()
    ok = sum(r["success"] for r in results)
    report = dict(policy=str(args.policy), control=str(args.control), servo=args.servo, seeds=seeds, fps=fps,
                  success=ok, trials=len(results), success_rate=ok / max(1, len(results)), results=results)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with args.out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["trial", "seed", "x_m", "y_m", "yaw_deg", "success", "end_reason", "time_s"])
        for r in results:
            writer.writerow([r["trial"], r["seed"], r["start"]["x_m"], r["start"]["y_m"], r["start"]["yaw_deg"],
                             r["success"], r["end_reason"], r["time_s"]])
    print(f"video {args.out} ({video.frames} frames, {fps} fps); success {ok}/{len(results)}", flush=True)


if __name__ == "__main__":
    main()
