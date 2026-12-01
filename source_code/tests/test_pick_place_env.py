"""Repeatable scene, reset and idle-physics checks for the initial environment."""

from itertools import product
import unittest
from unittest.mock import patch

from gymnasium.error import ResetNeeded
import mujoco
import numpy as np

from pick_place_sac.env import CAMERAS, PickPlaceEnv


class PickPlaceEnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = PickPlaceEnv()
        cls.addClassCleanup(cls.env.close)

    def test_scene_has_one_free_cube_and_visual_target(self):
        env = self.env
        model = env.model
        free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        self.assertEqual([model.joint(i).name for i in free], ["object_cube_free"])
        self.assertEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_cube"), -1)
        self.assertEqual(model.geom("object_cube_geom").type[0], mujoco.mjtGeom.mjGEOM_BOX)
        np.testing.assert_allclose(model.geom("object_cube_geom").size, 0.0125)
        np.testing.assert_allclose(model.geom("object_cube_geom").friction, [1.10, 0.02, 0.001])
        self.assertEqual(model.geom("object_cube_geom").condim[0], 4)
        self.assertAlmostEqual(model.body("object_cube").mass[0], 0.011)
        self.assertEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "placement_target"), -1)
        np.testing.assert_allclose(model.site("placement_target").size[:2], [0.025, 0.025])
        target = env.data.site_xpos[model.site("placement_target").id]
        np.testing.assert_allclose(env._world_to_base(target)[:2], [0.390, 0.0], atol=1e-10)
        self.assertGreater(model.site("placement_target").rgba[3], 0)
        for camera in CAMERAS:
            self.assertEqual(model.camera(camera).name, camera)
        self.assertEqual(model.site("gripperframe").name, "gripperframe")
        names = [model.geom(i).name for i in range(model.ngeom)]
        self.assertEqual(sum(name.startswith("fixed_jaw_collision_") for name in names), 178)
        self.assertEqual(sum(name.startswith("moving_jaw_collision_") for name in names), 119)

    def _assert_initial_state(self, state, info):
        env = self.env
        self.assertTrue(env.observation_space.contains(state))
        self.assertAlmostEqual(state[2], env.surface_z_m + 0.0125, places=10)
        self.assertAlmostEqual(env.surface_z_m, -0.0048495945, places=10)
        self.assertEqual(info["physics_time_s"], 0.0)
        self.assertFalse(info["cube_other_contacts"])
        cube_dof = env.model.joint("object_cube_free").dofadr[0]
        np.testing.assert_array_equal(env.data.qvel[cube_dof:cube_dof + 6], 0.0)
        floor = env.model.geom("floor").id
        cube = env.model.geom("object_cube_geom").id
        for contact in env.data.contact:
            pair = {int(contact.geom1), int(contact.geom2)}
            if floor in pair:
                self.assertEqual(pair, {floor, cube})
        self.assertAlmostEqual(env.data.joint("gripper").qpos[0], 0.2)

    def _assert_floor_support_after_step(self):
        # At exact geometric tangency the reset contact list is yaw-sensitive.
        # Gravity and the floor must produce support on the first idle step.
        _, _, _, _, info = self.env.step(0)
        self.assertTrue(info["cube_floor_contact"])
        self.assertFalse(info["cube_other_contacts"])

    def test_submission_and_additional_seeds(self):
        for seed in range(110):
            with self.subTest(seed=seed):
                (x, y, z, yaw), info = self.env.reset(seed=seed)
                self.assertGreaterEqual(x, 0.270)
                self.assertLessEqual(x, 0.330)
                self.assertGreaterEqual(y, -0.060)
                self.assertLessEqual(y, 0.060)
                self.assertGreaterEqual(yaw, -np.pi)
                self.assertLessEqual(yaw, np.pi)
                self._assert_initial_state(np.array([x, y, z, yaw]), info)
                self._assert_floor_support_after_step()

    def test_spawn_boundaries(self):
        for x, y, yaw in product((0.270, 0.330), (-0.060, 0.060), (-np.pi, -np.pi / 4, np.pi / 4, np.pi)):
            with self.subTest(x=x, y=y, yaw=yaw):
                bounds = np.repeat(np.array([[x], [y], [yaw]]), 2, axis=1)
                with patch.object(self.env, "_spawn_ranges", bounds):
                    state, info = self.env.reset(seed=0)
                self._assert_initial_state(state, info)
                np.testing.assert_allclose(state[:2], [x, y], atol=1e-10)
                self.assertAlmostEqual(np.cos(state[3] - yaw), 1.0)
                self._assert_floor_support_after_step()

    def test_reset_reproducibility_after_physics(self):
        for seed in (0, 4, 9, 109):
            with self.subTest(seed=seed):
                state, info = self.env.reset(seed=seed)
                self.env.step(0)
                x_again, info_again = self.env.reset(seed=seed)
                np.testing.assert_array_equal(state, x_again)
                self.assertEqual(info, info_again)

    def _assert_stable_at_rest(self, initial):
        for _ in range(40):
            state, reward, terminated, truncated, info = self.env.step(0)
            self.assertFalse(terminated or truncated)
            self.assertEqual(reward, 0.0)
            self.assertTrue(info["cube_floor_contact"])
            self.assertFalse(info["cube_other_contacts"])
        self.assertAlmostEqual(info["physics_time_s"], 2.0)
        np.testing.assert_allclose(state[:2], initial[:2], rtol=0, atol=1e-4)
        self.assertLess(abs(state[2] - initial[2]), 2.5e-4)
        self.assertLess(abs(state[3] - initial[3]), 1e-3)
        return state

    def test_spawn_remains_stable_with_robot_held(self):
        for seed in (0, 4, 9):
            with self.subTest(seed=seed):
                initial, _ = self.env.reset(seed=seed)
                self._assert_stable_at_rest(initial)

    def test_cube_above_marker_is_supported_only_by_floor(self):
        bounds = np.array([[0.390, 0.390], [0.0, 0.0], [0.0, 0.0]])
        with patch.object(self.env, "_spawn_ranges", bounds):
            initial, _ = self.env.reset(seed=0)
        visible = self._assert_stable_at_rest(initial)
        site_rgba = self.env.model.site("placement_target").rgba
        alpha = float(site_rgba[3])
        try:
            site_rgba[3] = 0
            with patch.object(self.env, "_spawn_ranges", bounds):
                initial, _ = self.env.reset(seed=0)
            hidden = self._assert_stable_at_rest(initial)
        finally:
            site_rgba[3] = alpha
        np.testing.assert_array_equal(visible, hidden)

    def test_physical_deadline_is_a_truncation(self):
        env = self.env
        env.reset(seed=0)
        self.assertEqual(env.success_hold_time_s, 2.0)
        for _ in range(599):
            _, _, terminated, truncated, _ = env.step(0)
            self.assertFalse(terminated or truncated)
        _, _, terminated, truncated, info = env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["end_reason"], "time_limit")
        self.assertAlmostEqual(info["physics_time_s"], 30.0, places=9)
        with self.assertRaises(ResetNeeded):
            env.step(0)
