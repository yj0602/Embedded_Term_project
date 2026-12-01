"""Check stage rewards, performance gates and privileged-information boundaries."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from stable_baselines3 import SAC

from pick_place_sac.diagnose_grasp import TRIALS
from pick_place_sac.diagnose_policy_task import reference_action, reference_commands
from pick_place_sac.grasp_curriculum import GraspCurriculumEnv, Promotion, grasp_potentials
from pick_place_sac.grasp_measurement import GraspMeasurement, measure
from pick_place_sac.pipeline import load_config
from pick_place_sac.policy_env import PolicyPickPlaceEnv
from pick_place_sac.train_grasp import build_model, save_state, stage_env, validate

import mujoco


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "policy_control_training.yaml"
CONFIG = load_config(ROOT / "grasp_curriculum.yaml")
GEO, WEIGHTS = CONFIG["geometry"], CONFIG["reward"]

ALIGNED = GraspMeasurement(
    pregrasp_distance=0.0, lateral=0.0, height=GEO["pregrasp_height_m"], grasp_distance=0.035, tilt=0.0,
    yaw_error=0.0, opening=GEO["open_target_rad"], clearance=0.0, cube_shift=0.0, goal_distance=0.09,
    bilateral=False, airborne=False,
)
LOW_OPEN = replace(ALIGNED, height=GEO["grasp_height_m"], grasp_distance=0.0)
HELD = replace(LOW_OPEN, opening=GEO["grasp_target_rad"], bilateral=True)
LIFTED = replace(HELD, clearance=0.045, airborne=True)


def total(m, stage):
    return sum(grasp_potentials(m, stage, GEO, WEIGHTS).values())


class PotentialTests(unittest.TestCase):
    def test_each_phase_of_the_route_increases_the_potential(self):
        far = replace(ALIGNED, pregrasp_distance=0.08, lateral=0.06, height=0.015, tilt=0.82, grasp_distance=0.06)
        for stage in (3, 4, 5, 6):
            values = [total(m, stage) for m in (far, ALIGNED, LOW_OPEN, HELD, LIFTED)]
            self.assertTrue(np.all(np.diff(values) > 0.5), (stage, values))
        self.assertGreater(total(ALIGNED, 1), total(far, 1))

    def test_descent_and_closing_leave_no_hover_optimum(self):
        heights = np.linspace(GEO["pregrasp_height_m"], GEO["grasp_height_m"], 15)
        down = [total(replace(ALIGNED, height=h, tilt=0.15, lateral=0.003), 2) for h in heights]
        self.assertTrue(np.all(np.diff(down) > 0.1), np.diff(down))
        self.assertGreater(down[-1] - down[0], 2 * WEIGHTS["failure_cost"] * 0.8)
        closing = [total(replace(LOW_OPEN, opening=o), 2) for o in np.linspace(0.25, 0.075, 10)]
        self.assertTrue(np.all(np.diff(closing) > 0.1), np.diff(closing))

    def test_sideways_approach_at_board_height_scores_below_the_route_above(self):
        beside = replace(ALIGNED, lateral=0.03, height=0.015, pregrasp_distance=0.046, grasp_distance=0.03)
        above = replace(beside, height=GEO["pregrasp_height_m"], pregrasp_distance=0.03)
        self.assertGreater(total(above, 2), total(beside, 2))

    def test_lifting_does_not_repay_approach_terms(self):
        before, after = (grasp_potentials(m, 3, GEO, WEIGHTS) for m in (HELD, LIFTED))
        for key in ("tcp_progress", "orientation", "jaw_readiness", "descent", "closing", "bilateral"):
            self.assertAlmostEqual(before[key], after[key], places=9)

    def test_lowering_over_the_goal_keeps_lift_credit(self):
        over = replace(LIFTED, goal_distance=0.0)
        low = replace(over, clearance=0.004)
        self.assertAlmostEqual(total(over, 4), total(low, 4), places=9)
        self.assertLess(total(replace(LIFTED, clearance=0.004), 4), total(LIFTED, 4) - 1)

    def test_touch_without_both_jaws_and_floor_squeezes_earn_no_lift(self):
        for m in (replace(LIFTED, bilateral=False), replace(HELD, clearance=0.045)):
            self.assertEqual(grasp_potentials(m, 3, GEO, WEIGHTS)["lift_height"], 0)
        self.assertEqual(grasp_potentials(HELD, 1, GEO, WEIGHTS)["bilateral"], 0)

    def test_any_cycle_of_states_returns_zero(self):
        cycle = [ALIGNED, LOW_OPEN, HELD, LOW_OPEN, HELD, ALIGNED]
        values = [total(m, 3) for m in cycle]
        self.assertAlmostEqual(float(np.sum(np.diff(values))), 0.0, places=9)


class PromotionTests(unittest.TestCase):
    def test_promotion_needs_consecutive_deterministic_passes(self):
        gate = Promotion(0.75, 2)
        self.assertFalse(gate.observe(True, 0.8))
        self.assertFalse(gate.observe(False, 1.0))
        self.assertFalse(gate.observe(True, 0.8))
        self.assertFalse(gate.observe(True, 0.7))
        self.assertFalse(gate.observe(True, 1.0))
        self.assertTrue(gate.observe(True, 1.0))


class StageEnvironmentTests(unittest.TestCase):
    def test_stage_wrapper_keeps_contract_physics_and_spawns(self):
        raw = PolicyPickPlaceEnv(policy_config_path=PROFILE, reward_mode="shaped")
        with raw, stage_env(1, CONFIG, PROFILE) as env:
            self.assertEqual(env.observation_space, raw.observation_space)
            self.assertEqual(env.action_space, raw.action_space)
            for name in ("body_mass", "geom_friction", "actuator_forcerange", "actuator_gainprm"):
                np.testing.assert_array_equal(getattr(env.unwrapped.model, name), getattr(raw.model, name))
            obs, info = env.reset(seed=22000)
            base_obs, _ = raw.reset(seed=22000, options={"diagnostic_spawn": CONFIG["fixed_spawn"]})
            np.testing.assert_array_equal(obs, base_obs)
            action = np.array([0.4, 0.1, 0.5, -0.1, 0.6, 0.2], dtype=np.float32)
            for _ in range(20):
                a, _, _, _, stage_info = env.step(action)
                b, _, _, _, base_info = raw.step(action)
                np.testing.assert_array_equal(a, b)
                # SAC's own command reaches the actuators unchanged.
                np.testing.assert_array_equal(stage_info["command"]["targets_rad"], base_info["command"]["targets_rad"])

    def test_random_stages_stay_inside_their_distribution(self):
        with stage_env(5, CONFIG, PROFILE) as env:
            half = np.array(CONFIG["stages"][4]["half_range"])
            for seed in range(22000, 22006):
                _, info = env.reset(seed=seed)
                self.assertTrue(np.all(np.abs(np.array(info["initial_spawn"]) - CONFIG["fixed_spawn"]) <= half + 1e-6))
            env.set_stage(6)
            _, first = env.reset(seed=22000)
            raw = PolicyPickPlaceEnv(policy_config_path=PROFILE)
            with raw:
                _, official = raw.reset(seed=22000)
            np.testing.assert_allclose(first["initial_spawn"], official["initial_spawn"])

    def test_stage_time_limit_truncates_and_final_stages_keep_thirty_seconds(self):
        with stage_env(1, CONFIG, PROFILE) as env:
            env.reset(seed=22000)
            for _ in range(551):
                _, _, done, cut, info = env.step(np.zeros(6, dtype=np.float32))
                if done or cut:
                    break
            self.assertTrue(cut)
            self.assertEqual(info["stage_end"], "stage_time_limit")
            self.assertAlmostEqual(info["physics_time_s"], CONFIG["stages"][0]["episode_s"], places=6)
        self.assertTrue(all(stage["episode_s"] == 30.0 for stage in CONFIG["stages"][3:]))

    def test_scripted_reference_passes_each_gate_and_earns_bonuses_once(self):
        trial = TRIALS[0]
        targets, _, _ = reference_commands(trial)
        config = {**CONFIG, "fixed_spawn": list(trial.spawn)}
        env = GraspCurriculumEnv(PolicyPickPlaceEnv(policy_config_path=PROFILE, reward_mode="shaped"), 4, config)
        sums = {}
        with env:
            env.reset(seed=22000)
            raw = env.unwrapped
            pose = mujoco.MjData(raw.model)
            done = cut = False
            while not (done or cut):
                tick = min(round(raw.data.time / raw.model.opt.timestep) + raw._control_ticks - 1, len(targets) - 1)
                action, _ = reference_action(raw, pose, targets[tick])
                _, _, done, cut, info = env.step(np.clip(action, -1, 1).astype(np.float32))
                for key, value in info["reward_terms"].items():
                    sums[key] = sums.get(key, 0.0) + value
        self.assertTrue(info["is_success"])
        self.assertTrue(all(info["stage_metrics"].values()), info["stage_metrics"])
        self.assertEqual(sums["alignment_once"], WEIGHTS["alignment_bonus"])
        self.assertEqual(sums["grasp_once"], WEIGHTS["grasp_bonus"])
        self.assertEqual(sums["lift_once"], WEIGHTS["lift_bonus"])
        # Setting the cube down and releasing it must not cancel grasp and carry credit.
        for key in ("bilateral", "lift_height", "goal_progress"):
            self.assertGreater(sums[key], 0, key)

    def test_measurement_height_follows_a_lifted_cube(self):
        with PolicyPickPlaceEnv(policy_config_path=PROFILE) as env:
            _, info = env.reset(seed=1, options={"diagnostic_spawn": [0.3, 0, 0]})
            low = measure(env, np.array([0.3, 0.0]), GEO)
            env.data.qpos[env._cube_qpos + 2] += 0.02
            mujoco.mj_forward(env.model, env.data)
            high = measure(env, np.array([0.3, 0.0]), GEO)
            self.assertAlmostEqual(low.height - high.height, high.clearance - max(low.clearance, 0), places=6)


class TrainingTests(unittest.TestCase):
    def test_snapshot_round_trip_and_development_seeds(self):
        self.assertGreaterEqual(CONFIG["evaluation"]["first_seed"], 1000)
        training = {**CONFIG["training"], "buffer_size": 600, "initial_random_steps": 100}
        with TemporaryDirectory() as directory, stage_env(1, CONFIG, PROFILE) as env:
            folder = Path(directory)
            model = build_model(env, training, 3, folder, env.unwrapped.control_period_s)
            self.assertAlmostEqual(model.gamma, np.exp(-0.01 / training["discount_time_s"]))
            model.tensorboard_log = None
            model.learn(120)
            save_state(folder, model, {"stage": 1, "timesteps": 120, "promoted": False, "confirmations": 0})
            self.assertFalse(list(folder.glob("tmp_*")))
            loaded = SAC.load(folder / "policy_resume.zip", device="cpu")
            obs, _ = env.reset(seed=22000)
            np.testing.assert_array_equal(loaded.predict(obs, deterministic=True)[0], model.predict(obs, deterministic=True)[0])
            summary, rows = validate(model, env, {**CONFIG["evaluation"], "trials_per_mode": 1})
            self.assertEqual([row["seed"] for row in rows], [22000, 22000])
            self.assertEqual(summary["episodes"], 2)


if __name__ == "__main__":
    unittest.main()
