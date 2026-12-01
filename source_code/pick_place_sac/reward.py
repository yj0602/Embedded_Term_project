"""Position-error baseline and contact-aware shaping over identical physics."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RewardState:
    tcp_to_cube_m: float
    cube_to_goal_m: float
    alignment_error: float
    clearance_m: float
    footprint_excess_m: float
    held_s: float
    grasped: bool
    lifted: bool
    carried: bool
    placed: bool
    bilateral: bool
    grasp_pose_error_m: float = 0.0
    released: bool = False


class PickPlaceReward:
    MODES = ("basic", "shaped")

    def __init__(self, config, mode=None):
        self.config = config
        self.mode = config["mode"] if mode is None else mode
        if self.mode not in self.MODES:
            raise ValueError(f"Unknown reward mode {self.mode!r}")

    def evaluate(self, before, after, *, elapsed_s, success, failure, timeout, interference):
        cfg = self.config
        terms = {
            "approach": cfg["distance_approach"] * (before.tcp_to_cube_m - after.tcp_to_cube_m),
            "goal": cfg["distance_goal"] * (before.cube_to_goal_m - after.cube_to_goal_m),
            "time": -cfg["time_cost_per_s"] * elapsed_s,
            "interference": -cfg["interference_cost"] * bool(interference),
            "success": cfg["success_bonus"] * success,
            "failure": -cfg["failure_penalty"] * failure,
            "timeout": -cfg["timeout_penalty"] * timeout,
        }
        if self.mode == "shaped":
            for milestone, key in (
                ("grasp", "grasped"), ("lift", "lifted"), ("carry", "carried"), ("place", "placed"),
            ):
                terms[milestone] = cfg[f"{milestone}_bonus"] * (getattr(after, key) and not getattr(before, key))
            terms["alignment"] = cfg["alignment_weight"] * (before.alignment_error - after.alignment_error) if not before.grasped else 0.0
            cap = cfg["lift_clearance_cap_m"]
            # A fixed coordinate potential within an uninterrupted grasp avoids a reward on regripping midair.
            delta_height = np.clip(after.clearance_m, 0, cap) - np.clip(before.clearance_m, 0, cap)
            terms["lift_progress"] = cfg["lift_height_weight"] * delta_height if before.bilateral and after.bilateral and not before.carried else 0.0
            terms["footprint"] = cfg["footprint_weight"] * (before.footprint_excess_m - after.footprint_excess_m) if before.carried else 0.0
            terms["hold_progress"] = cfg["hold_weight"] * (after.held_s - before.held_s)
            if cfg.get("grasp_pose_weight"):
                terms["grasp_pose"] = (
                    cfg["grasp_pose_weight"] * (before.grasp_pose_error_m - after.grasp_pose_error_m)
                    if not before.grasped else 0.0
                )
            if cfg.get("release_bonus"):
                terms["release"] = cfg["release_bonus"] * (after.released and not before.released)
        components = {key: float(value) for key, value in terms.items()}
        return float(sum(components.values())), components
