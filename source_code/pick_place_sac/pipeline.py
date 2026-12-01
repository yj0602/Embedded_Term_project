"""Shared setup for SAC training and simulation evaluation."""

import json
from pathlib import Path

import gymnasium as gym
import yaml

from .policy_env import PolicyPickPlaceEnv


SOURCE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAC_CONFIG = SOURCE_ROOT / "pick_place_sac_config.yaml"
SPAWN_MODES = ("fixed", "random")


def load_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


class FixedSpawn(gym.Wrapper):
    """Use the existing diagnostic reset option on every curriculum episode."""

    def __init__(self, env, spawn):
        super().__init__(env)
        self.spawn = list(spawn)

    def reset(self, *, seed=None, options=None):
        return self.env.reset(seed=seed, options={**(options or {}), "diagnostic_spawn": self.spawn})


def make_environment(*, spawn_mode, fixed_spawn, reward_mode, policy_config_path):
    if spawn_mode not in SPAWN_MODES:
        raise ValueError(f"Unknown spawn mode: {spawn_mode}")
    env = PolicyPickPlaceEnv(reward_mode=reward_mode, policy_config_path=policy_config_path)
    return FixedSpawn(env, fixed_spawn) if spawn_mode == "fixed" else env
