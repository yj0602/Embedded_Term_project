"""Shared setup for SAC training and simulation evaluation."""

import json
from hashlib import sha256
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml

from .policy_env import PolicyPickPlaceEnv


SOURCE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAC_CONFIG = SOURCE_ROOT / "pick_place_sac_config.yaml"
SPAWN_MODES = ("fixed", "random", "curriculum")


def load_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def control_digest(path):
    # Canonical contents stay identical across Git's LF/CRLF checkouts.
    encoded = json.dumps(load_config(path), sort_keys=True, allow_nan=False).encode()
    return sha256(encoded).hexdigest()


class FixedSpawn(gym.Wrapper):
    """Use the existing diagnostic reset option on every curriculum episode."""

    def __init__(self, env, spawn):
        super().__init__(env)
        self.spawn = list(spawn)

    def reset(self, *, seed=None, options=None):
        return self.env.reset(seed=seed, options={**(options or {}), "diagnostic_spawn": self.spawn})


class SpawnCurriculum(FixedSpawn):
    """Change the distribution on resets according to the shared transition schedule."""

    def __init__(self, env, spawn, stages):
        super().__init__(env, spawn)
        self.stages = stages
        self.steps = 0
        milestones = [stage["first_step"] for stage in stages]
        if not milestones or milestones[0] != 0 or any(a >= b for a, b in zip(milestones, milestones[1:])):
            raise ValueError("Specify strictly increasing curriculum first_step values from 0")
        bounds = env._spawn_ranges
        for stage in stages:
            if "half_range" in stage:
                half = np.asarray(stage["half_range"], dtype=float)
                if (half.shape != (3,) or not np.isfinite(half).all() or np.any(half < 0)
                    or np.any(self.spawn - half < bounds[:, 0] - 1e-12)
                    or np.any(self.spawn + half > bounds[:, 1] + 1e-12)):
                    raise ValueError("Curriculum range exceeds official spawn bounds")
        self.rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        stage = next(stage for stage in reversed(self.stages) if stage["first_step"] <= self.steps)
        self.stage_name = stage["name"]
        options = dict(options or {})
        options.pop("diagnostic_spawn", None)
        if "half_range" in stage:
            half = np.asarray(stage["half_range"])
            options["diagnostic_spawn"] = self.spawn + self.rng.uniform(-half, half)
        obs, info = self.env.reset(seed=seed, options=options)
        info["curriculum_stage"] = self.stage_name
        return obs, info

    def step(self, action):
        result = self.env.step(action)
        self.steps += 1
        return result


def make_environment(*, spawn_mode, fixed_spawn, reward_mode, policy_config_path, stages=None, render_mode=None):
    if spawn_mode not in SPAWN_MODES:
        raise ValueError(f"Unknown spawn mode: {spawn_mode}")
    env = PolicyPickPlaceEnv(reward_mode=reward_mode, policy_config_path=policy_config_path, render_mode=render_mode)
    if spawn_mode == "curriculum":
        return SpawnCurriculum(env, fixed_spawn, stages or [])
    return FixedSpawn(env, fixed_spawn) if spawn_mode == "fixed" else env
