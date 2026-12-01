"""Check the randomized task before and after completing the reward."""

import argparse

import numpy as np
from gymnasium.utils.env_checker import check_env

from .env import PushEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset-only", action="store_true")
    args = parser.parse_args()
    env = PushEnv()
    try:
        print("Observation:", env.observation_space)
        print("Action:", env.action_space)
        for scenario in env.scenario_names:
            obs, info = env.reset(seed=12, options={"scenario": scenario})
            assert env.observation_space.contains(obs)
            assert (obs.shape, obs.dtype) == ((38,), np.dtype("float32"))
            green = np.round(info["object_position"], 4)
            blue = np.round(info["target_position"], 4)
            print(f"{scenario}: green={green} blue={blue}")
        if args.reset_only:
            return
        check_env(env, skip_render_check=True)
        env.reset(seed=12, options={"scenario": "straight"})
        action = np.array([0.5, -0.25, 1.0], dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        terms = info["reward_terms"]
        assert np.isfinite(reward) and all(np.isfinite(v) for v in terms.values())
        assert np.isclose(sum(terms.values()), reward, rtol=0, atol=1e-9)
        print("Action XYZ:", action)
        print("Reward terms:", terms)
        print("Reward:", reward)
        print("Terminated / truncated:", terminated, truncated)
        print("Gymnasium API and reward sum OK")
    finally:
        env.close()


if __name__ == "__main__":
    main()
