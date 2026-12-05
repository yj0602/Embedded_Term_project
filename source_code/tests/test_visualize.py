"""Exercise simulation playback without opening a window."""

from contextlib import redirect_stderr, redirect_stdout
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from pick_place_sac import visualize
from pick_place_sac.pipeline import load_config
from pick_place_sac.policy_env import PolicyPickPlaceEnv


def run(*args):
    with redirect_stdout(io.StringIO()) as output:
        code = visualize.main([str(arg) for arg in args])
    return code, output.getvalue()


class ClosingViewer(visualize.NoViewer):
    def __init__(self, checks):
        self.checks = checks

    def is_running(self):
        self.checks -= 1
        return self.checks >= 0


class VisualizeTests(unittest.TestCase):
    def test_stored_policies_find_their_profile_and_play(self):
        for preset in ("basic", "shaped"):
            selection = visualize.Selection(visualize.PRESETS[preset])
            self.assertEqual(selection.profile.parent, selection.policy.parent)
            self.assertEqual(selection.run["reward_mode"], preset)
            selection.load()
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            code, text = run("--preset", "shaped", "--headless", "--max-time", "0.2",
                             "--log", folder / "t.csv", "--summary", folder / "s.json")
            self.assertEqual(code, 0)
            self.assertIn("simulation only", text)
            with (folder / "t.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 20)
            for key in ("tcp_x_m", "gripper_actual_rad", "bilateral", "lifted", "ik_rejected", "collision", "success"):
                self.assertIn(key, rows[0])
            summary = json.loads((folder / "s.json").read_text(encoding="utf-8"))
            self.assertEqual(summary[0]["seed"], 22000)

    def test_playback_is_deterministic_and_random_spawn_follows_the_seed(self):
        def summary(*args):
            _, text = run("--preset", "shaped", "--headless", "--max-time", "0.1", *args)
            return [json.loads(line) for line in text.splitlines() if line.startswith("{")]

        self.assertEqual(summary(), summary())
        random = summary("--spawn", "random", "--seed", 5, "--episodes", 2)
        self.assertEqual([item["seed"] for item in random], [5, 6])
        with PolicyPickPlaceEnv() as env:
            _, info = env.reset(seed=6)
        np.testing.assert_allclose(random[1]["initial_xy_m"], info["initial_spawn"][:2])

    def test_mismatched_profile_and_bad_arguments_are_refused(self):
        root = visualize.SOURCE_ROOT
        with self.assertRaisesRegex(ValueError, "different control"):
            run("--preset", "shaped", "--policy-config", root / "policy_control.yaml", "--headless")
        for args in (["--preset", "shaped", "--speed", "0"], [], ["--diagnostic", "--spawn", "random"],
                     ["--policy", "missing.zip"], ["--preset", "shaped", "--stage", "1"]):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                run(*args)

    def test_closing_the_window_and_viewer_keys_end_the_loop(self):
        selection = visualize.Selection(visualize.PRESETS["shaped"])
        geometry = load_config(visualize.SOURCE_ROOT / "grasp_curriculum.yaml")["geometry"]
        env = visualize.build_environment(selection, spawn="fixed", stage=None, trial=None,
                                          profile=selection.profile, render_mode=None)
        with env:
            monitor = visualize.Monitor(env.unwrapped, geometry, interval_s=10)
            source = visualize.PolicySource(selection.load())
            playback = visualize.Playback(1.0)
            args = dict(seed=1, realtime=False, out=lambda line: None)
            summary, outcome = visualize.play_episode(env, source, monitor, ClosingViewer(5), playback, **args)
            self.assertEqual((outcome, summary["steps"], summary["interrupted"]), ("closed", 5, True))
            playback.key(ord("N"))
            _, outcome = visualize.play_episode(env, source, monitor, visualize.NoViewer(), playback, **args)
            self.assertEqual(outcome, "next")
        playback.key(visualize.KEY_UP)
        self.assertEqual(playback.speed, 2.0)
        playback.key(ord(" "))
        self.assertTrue(playback.paused)

    def test_paused_overlay_freezes_before_the_first_action_and_clears_on_resume(self):
        selection = visualize.Selection(visualize.PRESETS["shaped"])
        geometry = load_config(visualize.SOURCE_ROOT / "grasp_curriculum.yaml")["geometry"]
        playback = visualize.Playback(1.0)
        playback.key(ord(" "))
        titles = []

        class ResumeViewer(visualize.NoViewer):
            def set_texts(self, texts):
                titles.append(texts[3].splitlines()[0])

            def sync(self):
                if playback.paused:
                    self_test.assertEqual(env.unwrapped.data.time, 0.0)
                    playback.key(ord(" "))

        self_test = self
        with visualize.build_environment(selection, spawn="fixed", stage=None, trial=None,
                                         profile=selection.profile, render_mode=None) as env:
            source = visualize.PolicySource(selection.load())
            monitor = visualize.Monitor(env.unwrapped, geometry, interval_s=1)
            summary, outcome = visualize.play_episode(
                env, source, monitor, ResumeViewer(), playback, seed=22000, realtime=False, max_time_s=0.01,
                out=lambda line: None,
            )
        self.assertEqual(titles, ["PAUSED at 0.00 s (Space to resume)", "SAC  x1"])
        self.assertEqual((outcome, summary["steps"]), ("done", 1))


if __name__ == "__main__":
    unittest.main()
