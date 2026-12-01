"""Load a trusted SAC archive and predict one normalized 6D action, without robot I/O."""

import argparse
import json
from pathlib import Path

from gymnasium.spaces import Box
import numpy as np
from stable_baselines3 import SAC


CONTRACT = "pick-place-obs33-action6-v1"
OBSERVATION_SIZE = 33
ACTION_SIZE = 6


def normalized_vector(value, size, label):
    # Validate before casting so slightly out-of-range input cannot round back into bounds.
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (size,) or not np.isfinite(vector).all() or np.any(np.abs(vector) > 1):
        raise ValueError(f"{label} must contain {size} finite values in [-1, 1]")
    return vector.astype(np.float32)


class SACInference:
    def __init__(self, policy_path, *, device="cpu"):
        self.model = SAC.load(Path(policy_path), device=device)
        if getattr(self.model, "pick_place_contract", None) != CONTRACT:
            raise ValueError(f"Policy does not declare the required contract {CONTRACT}")
        for space, size in ((self.model.observation_space, OBSERVATION_SIZE), (self.model.action_space, ACTION_SIZE)):
            if (
                not isinstance(space, Box) or space.shape != (size,) or space.dtype != np.float32
                or not np.all(space.low == -1) or not np.all(space.high == 1)
            ):
                raise ValueError(f"Policy must use a float32 Box([-1, 1], shape=({size},))")

    def verify_control_profile(self, digest):
        expected = getattr(self.model, "pick_place_control_sha256", None)
        if expected is not None and expected != digest:
            raise ValueError("The policy was trained with a different control configuration")

    def predict(self, observation):
        obs = normalized_vector(observation, OBSERVATION_SIZE, "Observation")
        action, _ = self.model.predict(obs, deterministic=True)
        return normalized_vector(action, ACTION_SIZE, "Action")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--observation", required=True, type=Path, help="JSON file with one normalized array of 33 values")
    args = parser.parse_args()
    observation = json.loads(args.observation.read_text(encoding="utf-8"))
    action = SACInference(args.policy).predict(observation)
    print(json.dumps({"contract": CONTRACT, "action": action.tolist(), "hardware_output": False}))


if __name__ == "__main__":
    main()
