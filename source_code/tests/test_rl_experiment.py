"""Exercise cadence scaling, action-arrival delay and reset-only curriculum."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np
import yaml

from pick_place_sac.pipeline import control_digest, load_config, make_environment
from pick_place_sac.episode_metrics import EpisodeMetrics, MILESTONES, summarize_episodes
from pick_place_sac.policy_env import PolicyPickPlaceEnv


PROFILE = Path(__file__).resolve().parents[1] / "policy_control_training.yaml"


class ExperimentTests(unittest.TestCase):
    def test_period_scales_both_rate_caps_without_changing_action_contract(self):
        caps = []
        for interval in (0.010, 0.020, 0.040, 0.050):
            with PolicyPickPlaceEnv(control_period_s=interval, policy_config_path=PROFILE) as env:
                self.assertEqual(env.model.opt.timestep, 0.002)
                self.assertEqual(env.action_space.shape, (6,))
                self.assertEqual(env.observation_space.shape, (33,))
                caps.append(np.r_[env.controller.xyz_scale, env.controller.max_step] / interval)
        np.testing.assert_allclose(caps, np.tile(caps[0], (4, 1)))

    def test_command_arrival_is_delayed_and_pending_actions_clear_on_reset(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.yaml"
            config = load_config(PROFILE)
            config["timing"]["command_latency_s"] = 0.030
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            with PolicyPickPlaceEnv(control_period_s=0.020, policy_config_path=path) as env:
                env.reset(seed=12340)
                ready = env.data.ctrl.copy()
                action = np.zeros(6, dtype=np.float32)
                action[-1] = 1.0
                _, _, _, _, hold = env.step(action)
                np.testing.assert_array_equal(env.data.ctrl, ready)
                self.assertEqual(hold["commands_applied"], 0)
                _, _, _, _, applied = env.step(-action)
                self.assertEqual(applied["commands_applied"], 1)
                self.assertGreater(env.data.ctrl[-1], ready[-1])
                env.reset(seed=12340)
                self.assertFalse(env._pending)
                np.testing.assert_array_equal(env.data.ctrl, ready)

    def test_curriculum_changes_only_spawn_on_reset(self):
        stages = [
            {"name": "fixed", "first_step": 0, "half_range": [0, 0, 0]},
            {"name": "near", "first_step": 1, "half_range": [0.006, 0.012, 0.18]},
            {"name": "random", "first_step": 2},
        ]
        args = dict(fixed_spawn=[0.3, 0, 0], reward_mode="basic", policy_config_path=PROFILE)
        with make_environment(spawn_mode="curriculum", stages=stages, **args) as env:
            obs, info = env.reset(seed=15000)
            np.testing.assert_allclose(info["initial_spawn"], [0.3, 0, 0])
            env.step(np.zeros(6))
            self.assertEqual(env.stage_name, "fixed")
            obs, info = env.reset(seed=15001)
            self.assertEqual(info["curriculum_stage"], "near")
            self.assertTrue(np.all(np.abs(info["initial_spawn"] - np.array([0.3, 0, 0])) <= stages[1]["half_range"]))
            env.step(np.zeros(6))
            obs, info = env.reset(seed=15002)
            with make_environment(spawn_mode="random", **args) as reference:
                _, expected = reference.reset(seed=15002)
                np.testing.assert_array_equal(info["initial_spawn"], expected["initial_spawn"])

    def test_canonical_profile_digest_ignores_yaml_line_endings(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.yaml"
            path.write_bytes(PROFILE.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
            self.assertEqual(control_digest(path), control_digest(PROFILE))

    def test_episode_summary_serializes_contact_counts(self):
        metrics = EpisodeMetrics()
        info = {
            "commands_applied": 1, "commands_rejected": 0, "contact_loss_events": np.int64(1),
            "loaded_physics_ticks": np.int64(5), "interference": (), "held_s": 0,
            "reward_terms": {"test": 0.5}, "command": {"targets_rad": np.zeros(6)},
            "robot_qpos_rad": np.zeros(6), **dict.fromkeys(MILESTONES, np.bool_(True)),
        }
        metrics.update(0.5, info)
        row = {"success": np.bool_(True), "physics_time_s": 1.0, **metrics.row(info)}
        score = summarize_episodes([row])
        self.assertEqual(score["contact_loss_rate_among_loaded_episodes"], 1.0)
        self.assertEqual(score["successes"], 1)
        self.assertEqual(json.loads(json.dumps(score))["released_rate"], 1.0)
