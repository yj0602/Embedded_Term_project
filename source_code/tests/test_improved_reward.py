from contextlib import closing
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from pick_place_sac.improved_reward import ImprovedReward, ShapingState, TERMS, yaw_error
from pick_place_sac.sensor36 import BASIC_TERMS, make_env


BASE = dict(time=-.004, interference=0., success=0., failure=0., timeout=0., approach=.3, goal=.7)
READY = ShapingState((.30, 0.), (0., 0., .008), .002, .002, .0, .0, .05, .09, 0., 0., 0.,
                     False, True, True, False, False, False, False, False)
GRASP = replace(READY, bilateral=True, robot_contact=True, weaker_force=1., bilateral_streak=.20)
AIR = replace(GRASP, supported=False, clearance=.010, lifted=True)


class ImprovedRewardTest(unittest.TestCase):
    def setUp(self):
        self.reward = ImprovedReward()
        self.reward.reset(READY)

    def step(self, before, after, *, action=1., held=False, base=BASE):
        return self.reward.evaluate(before, after, gripper_action=action, elapsed_s=.04,
                                    held_in_air=held, base_terms=base)

    def test_approach_and_yaw_record_only_improvements(self):
        far = replace(READY, grasp_distance=.06, grasp_xy_error=.035, yaw_error=np.deg2rad(30.))
        self.reward.reset(far)
        total, terms = self.step(far, READY)
        self.assertGreater(terms["approach"], 0)
        self.assertGreater(terms["yaw_alignment"], 0)
        self.assertGreater(total, self.step(READY, far)[0])
        self.assertAlmostEqual(self.step(far, READY)[0], BASE["time"])
        self.assertAlmostEqual(yaw_error(.2 + np.pi / 2, .2), 0.)

    def test_early_closure_and_ground_push_lose_reward(self):
        misaligned = replace(READY, yaw_error=np.deg2rad(30.))
        self.reward.reset(misaligned)
        total, terms = self.step(misaligned, misaligned, action=-1.)
        self.assertAlmostEqual(terms["premature_close"], -.012)
        self.assertLess(total, self.step(misaligned, misaligned)[0])
        self.assertEqual(self.step(READY, READY, action=-1.)[1]["premature_close"], 0.)
        pushed = replace(READY, cube_xy=(.32, 0.), goal_distance=.07)
        total, terms = self.step(READY, pushed)
        self.assertAlmostEqual(terms["prelift_push"], -.38)
        self.assertEqual(terms["transport"], 0.)
        self.assertLess(total, 0.)

    def test_exploration_costs_are_local_bounded_and_reset(self):
        self.reward = ImprovedReward(exploration=True)
        near = replace(READY, yaw_error=np.deg2rad(30.))
        far = replace(near, grasp_distance=.05)
        self.reward.reset(far)
        self.assertEqual(self.step(far, far, action=-1.)[1]["premature_close"], 0.)
        self.assertEqual(self.step(near, near, action=0.)[1]["premature_close"], 0.)
        interference = {**BASE, "interference": -.05}
        _, first = self.step(near, near, action=-1., base=interference)
        self.assertAlmostEqual(first["premature_close"], -.0024)
        self.assertAlmostEqual(first["interference"], -.006)
        for _ in range(120):
            _, last = self.step(near, near, action=-1., base=interference)
        self.assertAlmostEqual(self.reward.close_cost, .25)
        self.assertAlmostEqual(self.reward.interference_cost, .40)
        self.assertEqual((last["premature_close"], last["interference"]), (0., 0.))
        self.reward.reset(near)
        _, reset = self.step(near, near, action=-1., base=interference)
        self.assertEqual(reset["premature_close"], first["premature_close"])
        self.assertEqual(reset["interference"], first["interference"])

    def test_stable_grasp_requires_quality_and_pays_once(self):
        weak = replace(GRASP, weaker_force=.20)
        brief = replace(GRASP, bilateral_streak=.16)
        self.assertEqual(self.step(READY, weak)[1]["stable_grasp"], 0.)
        self.assertEqual(self.step(READY, brief)[1]["stable_grasp"], 0.)
        self.assertEqual(self.step(READY, GRASP)[1]["stable_grasp"], .8)
        self.step(GRASP, READY)
        self.assertEqual(self.step(READY, GRASP)[1]["stable_grasp"], 0.)
        self.reward.reset(READY)
        self.assertEqual(self.step(READY, GRASP)[1]["stable_grasp"], .8)

    def test_lift_pays_for_actual_clearance_only_and_caps_repeated_lifts(self):
        self.step(READY, GRASP)
        self.assertEqual(self.step(GRASP, replace(GRASP, grasp_z_error=.02))[1]["lift_height"], 0.)
        self.assertAlmostEqual(self.step(AIR, AIR, held=True)[1]["lift_height"], 1.5 * .010 / .018)
        self.step(AIR, GRASP)
        self.assertEqual(self.step(AIR, AIR, held=True)[1]["lift_height"], 0.)
        high = replace(AIR, clearance=.030)
        self.assertAlmostEqual(self.step(AIR, high, held=True)[1]["lift_height"], 1.5 * .008 / .018)
        self.assertEqual(self.step(high, replace(high, clearance=.05), held=True)[1]["lift_height"], 0.)

    def test_transport_only_pays_for_new_held_progress(self):
        self.step(READY, replace(READY, goal_distance=.07))
        held = replace(AIR, goal_distance=.07)
        self.assertEqual(self.step(AIR, held, held=True)[1]["transport"], 0.)
        closer = replace(held, goal_distance=.06)
        self.assertAlmostEqual(self.step(held, closer, held=True)[1]["transport"], .125)
        self.step(closer, held, held=True)
        self.assertEqual(self.step(held, closer, held=True)[1]["transport"], 0.)

    def test_slip_and_brief_airborne_contact_loss_are_capped(self):
        self.step(AIR, AIR, held=True)
        shifted = replace(AIR, cube_in_tcp=(.015, 0., .008))
        self.assertAlmostEqual(self.step(AIR, shifted, held=True)[1]["slip"], -.4)
        self.step(shifted, AIR, held=True)
        self.assertEqual(self.step(AIR, shifted, held=True)[1]["slip"], 0.)
        for expected in (-.6, 0.):
            self.reward.contact_sample(lifted=True, bilateral=True, floor_supported=False)
            self.reward.contact_sample(lifted=True, bilateral=False, floor_supported=False)
            self.reward.contact_sample(lifted=True, bilateral=True, floor_supported=False)
            self.assertEqual(self.step(AIR, AIR)[1]["airborne_loss"], expected)

    def test_placement_release_and_success_require_correct_conditions(self):
        carrying = replace(AIR, carried=True, inside=True)
        outside = replace(carrying, supported=True, inside=False)
        placed = replace(outside, inside=True)
        premature = replace(carrying, bilateral=False, open_reached=True, robot_contact=False)
        released = replace(placed, bilateral=False, open_reached=True, robot_contact=False)
        self.assertEqual(self.step(carrying, outside)[1]["placement"], 0.)
        self.assertEqual(self.step(carrying, premature)[1]["release"], 0.)
        self.assertEqual(self.step(carrying, placed)[1]["placement"], 1.)
        self.reward.contact_sample(lifted=True, bilateral=True, floor_supported=True)
        self.reward.contact_sample(lifted=True, bilateral=False, floor_supported=True)
        total, terms = self.step(placed, released, base={**BASE, "success": 25.})
        self.assertEqual(set(terms), set(TERMS))
        self.assertAlmostEqual(total, 26. - .004)
        self.assertEqual(terms["airborne_loss"], 0.)
        self.assertEqual(self.step(released, placed)[1]["placement"], 0.)
        self.assertEqual(self.step(placed, released)[1]["release"], 0.)

    def test_unchanged_observation_actions_and_simulation(self):
        bundle = Path("policies/sensor36_final")
        control, calibration = bundle / "policy_control.yaml", bundle / "calibration.json"
        with closing(make_env(control, calibration, reward="basic")) as basic, \
             closing(make_env(control, calibration, reward="improved")) as improved:
            for seed in (62501, 62502):
                a, _ = basic.reset(seed=seed)
                b, info = improved.reset(seed=seed)
                np.testing.assert_array_equal(a, b)
                self.assertEqual(info["reward_mode"], "improved")
                for action in np.random.default_rng(seed).uniform(-1, 1, size=(12, 6)).astype(np.float32):
                    a, _, done_a, truncated_a, info_a = basic.step(action)
                    b, value, done_b, truncated_b, info_b = improved.step(action)
                    np.testing.assert_array_equal(a, b)
                    np.testing.assert_array_equal(basic.data.qpos, improved.data.qpos)
                    np.testing.assert_array_equal(basic.data.ctrl, improved.data.ctrl)
                    self.assertEqual((done_a, truncated_a, info_a["is_success"]),
                                     (done_b, truncated_b, info_b["is_success"]))
                    self.assertEqual(set(info_a["reward_terms"]), set(BASIC_TERMS))
                    self.assertEqual(set(info_b["reward_terms"]), set(TERMS))
                    self.assertAlmostEqual(value, sum(info_b["reward_terms"].values()))


if __name__ == "__main__":
    unittest.main()
