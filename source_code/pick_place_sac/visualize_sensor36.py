import argparse
import time
from pathlib import Path

import mujoco.viewer
from stable_baselines3 import SAC

from .sensor36 import make_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=36000)
    args = parser.parse_args()

    root = Path("policies/sensor36_final")

    model = SAC.load(root / "policy.zip", device="cpu")

    env = make_env(
        root / "policy_control.yaml",
        root / "calibration.json"
    )

    obs, info = env.reset(seed=args.seed)

    try:
        with mujoco.viewer.launch_passive(
            env.model, env.data
        ) as viewer:

            while viewer.is_running():
                start = time.monotonic()

                action, _ = model.predict(
                    obs, deterministic=True
                )

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                viewer.sync()

                if terminated or truncated:
                    print("Success:", info["is_success"])
                    print("Time:", env.data.time)
                    print("Reason:", info["end_reason"])
                    break

                elapsed = time.monotonic() - start
                time.sleep(
                    max(0, env.control_period_s - elapsed)
                )

            while viewer.is_running():
                viewer.sync()
                time.sleep(0.03)

    finally:
        env.close()


if __name__ == "__main__":
    main()
