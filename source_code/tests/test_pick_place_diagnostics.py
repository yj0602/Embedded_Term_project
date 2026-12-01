"""Headless regression checks for the scripted hardware-independent diagnostic."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from pick_place_sac.diagnose_grasp import MIN_CLEARANCE_M, TRIALS, run_lift
from pick_place_sac.diagnostics import DiagnosticControl, JawGapGauge
from pick_place_sac.env import PickPlaceEnv


class GraspDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = PickPlaceEnv()
        cls.addClassCleanup(cls.env.close)
        cls.control = DiagnosticControl(cls.env)

    def setUp(self):
        self.env.reset(options={"diagnostic_spawn": TRIALS[0].spawn})

    def test_gripper_actuation_changes_actual_surface_gap(self):
        self.control.set_gripper(0.1)
        self.control.advance(0.6)
        gauge = JawGapGauge(self.control)
        self.control.set_gripper(-0.17453)
        self.control.advance(0.6)
        closed, _ = gauge.measure()
        self.control.set_gripper(0.25)
        self.control.advance(0.6)
        opened, _ = gauge.measure()
        command, actual = self.control.gripper_state()
        self.assertAlmostEqual(actual, command, places=3)
        self.assertGreater(opened, 0.025)
        self.assertGreater(opened, closed)
        self.assertFalse(self.control.contacts()["interference"])
        with self.assertRaises(ValueError):
            self.control.set_gripper(2.0)

    def test_ik_writes_commands_and_leaves_cube_state_untouched(self):
        before = self.env.data.qpos.copy()
        accepted, residual = self.control.set_eef_target([0.252, 0.0, 0.060])
        self.assertTrue(accepted)
        self.assertLess(residual, 0.001)
        np.testing.assert_array_equal(self.env.data.qpos, before)
        self.assertEqual(self.env.data.time, 0)
        self.control.advance(1.0)
        np.testing.assert_allclose(self.control.eef_position(), [0.252, 0.0, 0.060], atol=0.001)

    def test_central_stable_physical_lift(self):
        with TemporaryDirectory() as folder:
            with patch("pick_place_sac.diagnose_grasp.save_views"):
                result = run_lift(self.control, TRIALS[0], Path(folder))
            self.assertTrue((Path(folder) / "central-trace.csv").is_file())
        self.assertTrue(result["lift_pass"], result)
        self.assertTrue(result["both_jaws_sampled"])
        self.assertGreater(result["hold_min_clearance_m"], MIN_CLEARANCE_M)
        self.assertAlmostEqual(result["hold_s"], 1.0)
