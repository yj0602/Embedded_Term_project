"""Advanced Pick-and-place scoring from consecutive physics samples."""

import numpy as np


def bottom_face(center, rotation, half_size):
    """Return the four vertices of the cube's local -Z face in base_link."""
    signs = np.array([[-1, -1, -1], [-1, 1, -1], [1, -1, -1], [1, 1, -1]])
    return center + (signs * half_size) @ rotation.T


class PlacementTracker:
    def __init__(self, target_xy, side_m, hold_s, deadline_s, *, initial_clean):
        self.target_xy = np.asarray(target_xy)
        self.half_m = side_m / 2
        self.hold_s = hold_s
        self.deadline_s = deadline_s
        self.initial_clean = initial_clean
        self.grasped = self.lifted = self.carried = self.placed = False
        self._carrying = False
        self._target_reached_with_grip = False
        self._hold_start = None
        self.held_s = self.longest_hold_s = 0.0
        self.terminated = self.truncated = False
        self.inside = False

    def update(self, time_s, center_xy, corners_xy, clearance_m, *,
               bilateral, floor_supported, robot_contact, open_reached, upright):
        if self.terminated or self.truncated:
            return
        eps = 1e-9
        if time_s > self.deadline_s + eps:
            self.truncated = True
            return
        self.inside = bool(np.all(np.abs(corners_xy - self.target_xy) <= self.half_m + eps))
        self.grasped |= bilateral
        if bilateral and not floor_supported and clearance_m >= 0.010:
            self.lifted = self._carrying = True
        if self._carrying and bilateral and not floor_supported:
            if np.all(np.abs(center_xy - self.target_xy) <= self.half_m + eps):
                self.carried = self._target_reached_with_grip = True
        if floor_supported and bilateral and self._target_reached_with_grip:
            self.placed = True
        if not bilateral:
            self._carrying = self._target_reached_with_grip = False

        eligible = (
            self.initial_clean and self.grasped and self.lifted and self.carried and self.placed
            and floor_supported and self.inside and upright and open_reached and not robot_contact
        )
        if eligible:
            if self._hold_start is None:
                self._hold_start = time_s
            self.held_s = time_s - self._hold_start
            self.longest_hold_s = max(self.longest_hold_s, self.held_s)
            self.terminated = self.held_s >= self.hold_s - eps
        else:
            self._hold_start = None
            self.held_s = 0.0
        self.truncated = not self.terminated and time_s >= self.deadline_s - eps
