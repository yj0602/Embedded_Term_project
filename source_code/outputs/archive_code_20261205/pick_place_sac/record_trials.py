"""Record every trial of a frozen policy in one uncut real-time video with a result page.

Official seeds 0-9 are for the final policy only, so they need --official.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .pipeline import SOURCE_ROOT, load_config, write_json
from .visualize import Monitor, NoViewer, Playback, PolicySource, Selection, VideoRecorder, build_environment, play_episode


class TrialRecorder(VideoRecorder):
    """Adds the trial number, seed and elapsed physics time required for submission."""

    def __init__(self, path, fps):
        super().__init__(path, fps, 1.0)
        self.fps = fps
        self.header = ""

    def text(self, image, line, xy, scale=0.6, color=(255, 255, 255)):
        for shade, width in (((0, 0, 0), 4), (color, 1)):
            self.cv2.putText(image, line, xy, self.cv2.FONT_HERSHEY_SIMPLEX, scale, shade, width, self.cv2.LINE_AA)

    def capture(self, env, caption, *, force=False):
        if not force and env.data.time < self.next_time - 1e-9:
            return
        self.next_time += self.period_s
        image = np.hstack([env.render_camera(name) for name in ("top_view", "front_view")])
        self.last = self.cv2.cvtColor(image, self.cv2.COLOR_RGB2BGR)
        self.text(self.last, f"{self.header}   t = {env.data.time:5.2f} s / {env.max_physics_time_s:.0f} s", (12, 28), 0.7)
        self.text(self.last, caption.split("  ", 1)[1], (12, 56), 0.5)
        self.writer.write(self.last)
        self.frames += 1

    def verdict(self, row, seconds=1.5):
        image = self.last.copy()
        color = (90, 230, 90) if row["success"] else (80, 80, 255)
        label = "SUCCESS" if row["success"] else f"FAIL ({row['end_reason']})"
        self.text(image, f"{label} at {row['physics_time_s']:.2f} s", (12, 90), 0.8, color)
        self.hold(image, seconds)

    def hold(self, image, seconds):
        for _ in range(round(seconds * self.fps)):
            self.writer.write(image)
            self.frames += 1

    def result_page(self, rows, seconds=6.0):
        page = np.zeros((480, 1280, 3), dtype=np.uint8)
        wins = sum(row["success"] for row in rows)
        self.text(page, f"Success {wins}/{len(rows)} = {wins / len(rows):.0%}", (40, 50), 1.0)
        for index, row in enumerate(rows):
            color = (90, 230, 90) if row["success"] else (80, 80, 255)
            self.text(page, f"Trial {row['trial']:2d}  seed {row['seed']:<6d} start ({row['start_x_m']:.3f}, {row['start_y_m']:+.3f}) m, "
                      f"yaw {np.rad2deg(row['start_yaw_rad']):+6.1f} deg   {row['physics_time_s']:5.2f} s   "
                      f"{'SUCCESS' if row['success'] else row['end_reason']}", (40, 90 + 37 * index), 0.6, color)
        self.hold(page, seconds)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new folder for the video and the trial table")
    parser.add_argument("--official", action="store_true", help="use official seeds 0-9 with a policy that will not change")
    parser.add_argument("--seed", type=int, default=30000, help="first development seed without --official")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--fps", type=int, default=25)
    args = parser.parse_args(argv)
    if not args.official and args.seed < 1000:
        parser.error("Seeds below 1000 are reserved for the official evaluation")
    if not 1 <= args.episodes <= 10:
        parser.error("Record one to ten trials")
    import torch

    torch.set_num_threads(1)
    first, count = (0, 10) if args.official else (args.seed, args.episodes)
    selection = Selection(args.policy)
    source = PolicySource(selection.load())
    geometry = load_config(selection.curriculum or SOURCE_ROOT / "grasp_curriculum.yaml")["geometry"]
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    with build_environment(selection, spawn="random", stage=None, trial=None, profile=selection.profile,
                           render_mode="rgb_array") as env:
        raw = env.unwrapped
        recorder = TrialRecorder(args.out / "trials.mp4", args.fps)
        try:
            for trial, seed in enumerate(range(first, first + count), 1):
                _, info = env.reset(seed=seed)
                start = info["initial_spawn"]
                recorder.header = f"Trial {trial}/{count}   Seed {seed}"
                recorder.reset()
                recorder.capture(raw, "SAC  ready pose", force=True)
                summary, _ = play_episode(
                    env, source, Monitor(raw, geometry, interval_s=1e9), NoViewer(), Playback(1.0),
                    seed=seed, recorder=recorder, realtime=False, out=lambda line: None,
                )
                row = {"trial": trial, "start_x_m": start[0], "start_y_m": start[1], "start_yaw_rad": start[2],
                       **{key: value for key, value in summary.items() if key not in ("initial_xy_m", "interrupted")}}
                rows.append(row)
                recorder.capture(raw, "SAC  final state", force=True)
                recorder.verdict(row)
                print(json.dumps(row), flush=True)
            recorder.result_page(rows)
        finally:
            recorder.close()
    with (args.out / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    wins = sum(row["success"] for row in rows)
    write_json(args.out / "summary.json", {
        "official": args.official, "policy": selection.policy.name, "seeds": [row["seed"] for row in rows],
        "successes": wins, "success_rate": wins / len(rows), "control_period_s": raw.control_period_s,
        "hardware_validated": False,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
