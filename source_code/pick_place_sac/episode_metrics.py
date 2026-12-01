"""Common control and task metrics from Gym info. No policy input is changed."""

from collections import Counter

import gymnasium as gym
import numpy as np


MILESTONES = ("grasped", "lifted", "carried", "placed", "released")


class EpisodeMetrics:
    def __init__(self):
        self.steps = self.applied = self.rejected = self.losses = self.loaded_ticks = self.interference = 0
        self.episode_return = self.max_hold = self.tracking_square_sum = 0.0
        self.terms = Counter()

    def update(self, reward, info):
        self.steps += 1
        self.episode_return += reward
        self.applied += info["commands_applied"]
        self.rejected += info["commands_rejected"]
        self.losses += int(info["contact_loss_events"])
        self.loaded_ticks += int(info["loaded_physics_ticks"])
        self.interference += bool(info["interference"])
        self.max_hold = max(self.max_hold, info["held_s"])
        self.terms.update(info["reward_terms"])
        error = info["command"]["targets_rad"] - info["robot_qpos_rad"]
        self.tracking_square_sum += float(np.mean(error ** 2))

    def row(self, info):
        return {
            "steps": self.steps, "return": self.episode_return,
            "applied_commands": self.applied, "ik_rejected_steps": self.rejected,
            "ik_rejection_rate": self.rejected / max(self.applied, 1),
            "interference_steps": self.interference, "max_hold_s": self.max_hold,
            "contact_loss_events": self.losses, "loaded_physics_ticks": self.loaded_ticks,
            "joint_tracking_rmse_rad": np.sqrt(self.tracking_square_sum / self.steps),
            **{k: bool(info[k]) for k in MILESTONES},
            **{f"reward_{key}": value for key, value in sorted(self.terms.items())},
        }


class LoggedEpisodes(gym.Wrapper):
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.metrics = EpisodeMetrics()
        self.initial = info["initial_spawn"]
        self.stage = info.get("curriculum_stage", self.default_stage)
        return obs, info

    def __init__(self, env, default_stage):
        super().__init__(env)
        self.default_stage = default_stage

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.metrics.update(reward, info)
        if terminated or truncated:
            info["task_metrics"] = {
                "stage": self.stage, "start_x_m": self.initial[0], "start_y_m": self.initial[1],
                "start_yaw_rad": self.initial[2], "success": info["is_success"],
                "truncated": truncated, "end_reason": info["end_reason"],
                "physics_time_s": info["physics_time_s"], **self.metrics.row(info),
            }
        return obs, reward, terminated, truncated, info


def summarize_episodes(rows):
    total = len(rows)
    loaded = sum(bool(row["loaded_physics_ticks"] > 0) for row in rows)
    losses = sum(bool(row["contact_loss_events"] > 0) for row in rows)
    successes = sum(bool(row["success"]) for row in rows)
    term_keys = sorted(key for key in rows[0] if key.startswith("reward_"))
    return {
        "successes": successes,
        "success_rate": successes / total,
        **{f"{k}_rate": sum(bool(row[k]) for row in rows) / total for k in MILESTONES},
        "ik_rejection_rate": sum(row["ik_rejected_steps"] for row in rows) / max(1, sum(row["applied_commands"] for row in rows)),
        "contact_loss_episodes": losses, "loaded_episodes": loaded,
        "contact_loss_rate_among_loaded_episodes": losses / loaded if loaded else None,
        "mean_return": float(np.mean([row["return"] for row in rows])),
        "mean_episode_steps": float(np.mean([row["steps"] for row in rows])),
        "mean_physics_time_s": float(np.mean([row["physics_time_s"] for row in rows])),
        "mean_reward_terms": {key.removeprefix("reward_"): float(np.mean([row[key] for row in rows])) for key in term_keys},
    }
