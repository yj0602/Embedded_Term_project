"""Bounded, episode-local shaping for the Sensor36 pick-and-place task."""

from dataclasses import dataclass
from math import dist, radians

import numpy as np


VERSION = "sensor36-improved-v1"
EXPLORATION_VERSION = "sensor36-improved-v2"
EXPLORATION_CLOSE_PER_S = .06
EXPLORATION_CLOSE_CAP = .25
EXPLORATION_INTERFERENCE_SCALE = .12
EXPLORATION_INTERFERENCE_CAP = .40
WEIGHTS = {
    "approach": .8, "yaw_alignment": .35, "premature_close": -.30,
    "stable_grasp": .8, "lift_height": 1.5, "prelift_push": -20.,
    "transport": 1.25, "slip": -.4, "airborne_loss": -.6,
    "placement": 1., "release": 1.,
}
BASE_TERMS = ("time", "interference", "success", "failure", "timeout")
TERMS = (*BASE_TERMS, *WEIGHTS)


def clip01(value):
    return min(1., max(0., value))


def ramp(error, good, bad):
    return clip01((bad - error) / (bad - good))


def yaw_error(jaw_yaw, cube_yaw):
    return abs((jaw_yaw - cube_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)


@dataclass(frozen=True)
class ShapingState:
    cube_xy: tuple
    cube_in_tcp: tuple
    grasp_distance: float
    grasp_xy_error: float
    grasp_z_error: float
    yaw_error: float
    tilt: float
    goal_distance: float
    clearance: float
    weaker_force: float
    bilateral_streak: float
    bilateral: bool
    supported: bool
    upright: bool
    inside: bool
    open_reached: bool
    robot_contact: bool
    lifted: bool
    carried: bool

    @property
    def approach(self):
        return clip01(1. - self.grasp_distance / .10)

    @property
    def alignment(self):
        return ramp(self.grasp_xy_error, .015, .040) * clip01(1. - self.yaw_error / radians(45))

    @property
    def readiness(self):
        return (ramp(self.grasp_xy_error, .005, .015) * ramp(self.grasp_z_error, .003, .008)
                * ramp(self.yaw_error, radians(5), radians(15)) * ramp(self.tilt, radians(6), radians(15)))


class ImprovedReward:
    """Scores transitions using physical state without affecting the action or observation."""

    def __init__(self, *, exploration=False):
        self.exploration = exploration

    def reset(self, state):
        self.best_approach = state.approach
        self.best_alignment = state.alignment
        self.best_height = 0.
        self.best_goal_distance = state.goal_distance
        self.goal_scale = max(.10, state.goal_distance)
        self.slip_anchor = None
        self.max_slip = 0.
        self.stable_seen = self.grasp_paid = self.placement_paid = self.release_paid = self.loss_paid = False
        self.was_held_in_air = self.lost_in_air = False
        self.close_cost = self.interference_cost = 0.

    def contact_sample(self, *, lifted, bilateral, floor_supported):
        # On each physics sample, detect loss across successive samples even if the
        # jaws re-engage before the next policy decision.
        self.lost_in_air |= self.was_held_in_air and not bilateral and not floor_supported
        self.was_held_in_air = lifted and bilateral and not floor_supported

    def evaluate(self, before, after, *, gripper_action, elapsed_s, held_in_air, base_terms):
        terms = {key: float(base_terms[key]) for key in BASE_TERMS}
        terms.update(dict.fromkeys(WEIGHTS, 0.))
        if self.exploration:
            # For the stock profile this costs .006 per 40 ms in interference.
            cost = -terms["interference"] * EXPLORATION_INTERFERENCE_SCALE * elapsed_s / .04
            cost = min(cost, EXPLORATION_INTERFERENCE_CAP - self.interference_cost)
            self.interference_cost += cost
            terms["interference"] = -cost
        if not self.stable_seen:
            approach = max(self.best_approach, after.approach)
            alignment = max(self.best_alignment, after.alignment)
            terms["approach"] = WEIGHTS["approach"] * (approach - self.best_approach)
            terms["yaw_alignment"] = WEIGHTS["yaw_alignment"] * (alignment - self.best_alignment)
            self.best_approach, self.best_alignment = approach, alignment

        if not before.lifted:
            terms["prelift_push"] = WEIGHTS["prelift_push"] * max(0., dist(before.cube_xy, after.cube_xy) - .001)
            if before.supported and not before.bilateral:
                if self.exploration:
                    near = ramp(before.grasp_distance, .015, .040)
                    cost = EXPLORATION_CLOSE_PER_S * elapsed_s * clip01(-gripper_action) * near * (1. - before.readiness)
                    cost = min(cost, EXPLORATION_CLOSE_CAP - self.close_cost)
                    self.close_cost += cost
                    terms["premature_close"] = -cost
                else:
                    closure = (1. - gripper_action) / 2.
                    terms["premature_close"] = WEIGHTS["premature_close"] * elapsed_s * closure * (1. - before.readiness)

        stable = after.bilateral and after.bilateral_streak >= .20 - 1e-9
        self.stable_seen |= stable
        if stable and not self.grasp_paid and after.readiness >= .30 and after.weaker_force >= .25:
            terms["stable_grasp"] = WEIGHTS["stable_grasp"]
            self.grasp_paid = True

        new_goal_distance = min(self.best_goal_distance, after.goal_distance)
        if held_in_air and not before.carried:
            height = max(self.best_height, clip01(after.clearance / .018))
            terms["lift_height"] = WEIGHTS["lift_height"] * (height - self.best_height)
            self.best_height = height
        if held_in_air and after.lifted and not self.placement_paid:
            terms["transport"] = WEIGHTS["transport"] * (self.best_goal_distance - new_goal_distance) / self.goal_scale
        # Moving the cube closer without carrying consumes the same distance record.
        self.best_goal_distance = new_goal_distance

        if after.lifted and after.bilateral and not after.supported and not self.placement_paid:
            if self.slip_anchor is None:
                self.slip_anchor = after.cube_in_tcp
            slip = max(self.max_slip, clip01(dist(self.slip_anchor, after.cube_in_tcp) / .015))
            terms["slip"] = WEIGHTS["slip"] * (slip - self.max_slip)
            self.max_slip = slip
        if self.lost_in_air and not self.placement_paid and not self.loss_paid:
            terms["airborne_loss"] = WEIGHTS["airborne_loss"]
            self.loss_paid = True
        self.lost_in_air = False

        safely_supported = after.supported and after.upright and after.inside
        if not self.placement_paid and after.carried and safely_supported and after.bilateral:
            terms["placement"] = WEIGHTS["placement"]
            self.placement_paid = True
        if self.placement_paid and not self.release_paid and safely_supported and after.open_reached and not after.robot_contact:
            terms["release"] = WEIGHTS["release"]
            self.release_paid = True
        return sum(terms.values()), terms
