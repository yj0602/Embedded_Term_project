"""Persist every completed training episode and select validation checkpoints."""

import csv
from pathlib import Path
from time import monotonic

from stable_baselines3.common.callbacks import BaseCallback

from .episode_metrics import MILESTONES, summarize_episodes
from .evaluate import evaluate_model
from .pipeline import write_json


def append_csv(path, row):
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, row)
        if new:
            writer.writeheader()
        writer.writerow(row)


class TrainingLog(BaseCallback):
    def __init__(self, run_dir, evaluation, validation_env=None):
        super().__init__()
        self.run_dir = Path(run_dir)
        self.evaluation = evaluation
        self.validation_env = validation_env
        self.best = None
        self.start = self.validation_seconds = self.physics_s = 0.0

    def _on_training_start(self):
        self.start = monotonic()

    def _on_step(self):
        for info in self.locals["infos"]:
            if "task_metrics" in info:
                row = info["task_metrics"]
                self.physics_s += row["physics_time_s"]
                append_csv(self.run_dir / "training_episodes.csv", {
                    "timesteps": self.num_timesteps, "elapsed_wall_s": monotonic() - self.start,
                    "cumulative_completed_physics_s": self.physics_s, **row,
                })
        if self.validation_env is not None and self.num_timesteps % self.evaluation["interval"] == 0:
            self.validate()
        return True

    def validate(self):
        callback = self

        class CurrentPolicy:
            def predict(self, obs):
                return callback.model.predict(obs, deterministic=True)[0]

        started = monotonic()
        rows = evaluate_model(CurrentPolicy(), self.validation_env,
                              episodes=self.evaluation["episodes"], seed=self.evaluation["seed"])
        self.validation_seconds += monotonic() - started
        summary = summarize_episodes(rows)
        distance = sum(row["final_distance_m"] for row in rows) / len(rows)
        score = (summary["success_rate"], *(summary[f"{k}_rate"] for k in reversed(MILESTONES)), -distance)
        selection = {"timesteps": self.num_timesteps, "seed": self.evaluation["seed"],
                     **{k: v for k, v in summary.items() if k != "mean_reward_terms"},
                     "mean_final_distance_m": distance, **{f"reward_{k}": v for k, v in summary["mean_reward_terms"].items()}}
        append_csv(self.run_dir / "validation_history.csv", selection)
        if self.best is None or score > self.best:
            self.best = score
            self.model.save(self.run_dir / "policy_best.zip")
            write_json(self.run_dir / "best.json", selection)
        print(f"Validation steps={self.num_timesteps} success={summary['success_rate']:.0%} "
              f"grasp={summary['grasped_rate']:.0%} lift={summary['lifted_rate']:.0%}", flush=True)

    def _on_training_end(self):
        if self.validation_env is not None and not self.num_timesteps % self.evaluation["interval"] == 0:
            self.validate()
