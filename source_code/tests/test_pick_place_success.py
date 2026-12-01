"""Geometry, episode history and physical clock checks for Advanced success."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from pick_place_sac.diagnose_place import PlaceDiagnostic, TRIALS
from pick_place_sac.env import PickPlaceEnv
from pick_place_sac.success import PlacementTracker, bottom_face


GOAL = (0.390, 0.0)
SPAWN = (0.285, 0.0)


class SuccessTests(unittest.TestCase):
    def setUp(self):
        self.tracker = PlacementTracker(GOAL, 0.05, 2.0, 30.0, initial_clean=True)

    def sample(self, time, *, xy=GOAL, yaw=0.0, clearance=0.0, grip=False,
               floor=True, contact=False, opened=True, upright=True):
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        face = bottom_face(np.array([*xy, 0.0125 + clearance]), rotation, np.full(3, 0.0125))
        self.tracker.update(time, xy, face[:, :2], clearance, bilateral=grip,
                            floor_supported=floor, robot_contact=contact or grip,
                            open_reached=opened, upright=upright)

    def place(self):
        self.sample(1.0, xy=SPAWN, grip=True, opened=False)
        self.sample(2.0, xy=SPAWN, clearance=0.04, grip=True, floor=False, opened=False)
        self.sample(3.0, clearance=0.04, grip=True, floor=False, opened=False)
        self.sample(4.0, grip=True, opened=False)

    def test_center_inside_does_not_accept_rotated_corner_outside(self):
        self.place()
        self.sample(5.0, xy=(0.400, 0), yaw=np.pi / 4)
        self.sample(7.0, xy=(0.400, 0), yaw=np.pi / 4)
        self.assertFalse(self.tracker.inside)
        self.assertFalse(self.tracker.terminated)

    def test_unrotated_edge_inclusive_but_partial_overlap_fails(self):
        self.place()
        self.sample(5.0, xy=(0.402501, 0))
        self.assertFalse(self.tracker.inside)
        self.sample(6.0, xy=(0.4025, 0))
        self.sample(8.0, xy=(0.4025, 0))
        self.assertTrue(self.tracker.terminated)

    def test_held_at_target_or_contact_after_open_does_not_finish(self):
        self.place()
        self.sample(6.0, grip=True, opened=False)
        self.sample(7.0, contact=True)
        self.sample(9.0, contact=True)
        self.assertFalse(self.tracker.terminated)
        self.assertEqual(self.tracker.held_s, 0.0)

    def test_push_without_lift_has_no_placement_history(self):
        self.sample(1.0, xy=SPAWN, grip=True, opened=False)
        self.sample(2.0, grip=True, opened=False)
        self.sample(3.0)
        self.sample(5.0)
        self.assertFalse(self.tracker.placed)
        self.assertFalse(self.tracker.terminated)

    def test_loss_after_carry_is_not_a_supported_setdown(self):
        self.sample(1.0, xy=SPAWN, clearance=0.04, grip=True, floor=False, opened=False)
        self.sample(2.0, clearance=0.04, grip=True, floor=False, opened=False)
        self.sample(3.0, clearance=0.02, floor=False)
        self.sample(4.0)
        self.sample(6.0)
        self.assertTrue(self.tracker.carried)
        self.assertFalse(self.tracker.placed or self.tracker.terminated)

    def test_leaving_region_restarts_the_two_second_clock(self):
        self.place()
        self.sample(5.0)
        self.sample(6.9)
        self.sample(6.91, xy=(0.410, 0))
        self.assertEqual(self.tracker.held_s, 0.0)
        self.sample(7.0)
        self.sample(8.999)
        self.assertFalse(self.tracker.terminated)
        self.sample(9.0)
        self.assertTrue(self.tracker.terminated)

    def test_recontact_during_hold_restarts_clock(self):
        self.place()
        self.sample(5.0)
        self.sample(6.0, contact=True)
        self.sample(6.01)
        self.sample(8.0)
        self.assertFalse(self.tracker.terminated)
        self.sample(8.01)
        self.assertTrue(self.tracker.terminated)

    def test_exact_deadline_can_succeed(self):
        self.place()
        self.sample(28.0)
        self.sample(30.0)
        self.assertTrue(self.tracker.terminated)
        self.assertFalse(self.tracker.truncated)

    def test_timeout_prevents_late_success(self):
        self.place()
        self.sample(28.1)
        self.sample(30.0)
        self.sample(30.1)
        self.assertTrue(self.tracker.truncated)
        self.assertFalse(self.tracker.terminated)

    def test_unclean_start_and_overturned_cube_do_not_succeed(self):
        self.tracker.initial_clean = False
        self.place()
        self.sample(5.0)
        self.sample(7.0)
        self.assertFalse(self.tracker.terminated)
        self.tracker.initial_clean = True
        self.sample(8.0, upright=False)
        self.sample(10.0, upright=False)
        self.assertFalse(self.tracker.terminated)

    def test_central_full_physics_path(self):
        env = PickPlaceEnv()
        self.addCleanup(env.close)
        with TemporaryDirectory() as tmp, patch("pick_place_sac.diagnose_grasp.save_views"), patch("pick_place_sac.diagnose_place.save_views"):
            folder = Path(tmp)
            self.assertTrue(PlaceDiagnostic(env, folder).empty_path())
            result = PlaceDiagnostic(env, folder).execute(TRIALS[0])
        self.assertTrue(result["success"], result)
        self.assertGreater(result["final_footprint_margin_m"], 0)
        self.assertAlmostEqual(result["held_s"], 2.0)
        self.assertLess(result["time_s"], 30.0)
