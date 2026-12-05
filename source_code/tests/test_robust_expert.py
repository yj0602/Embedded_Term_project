"""Focused checks for the new expert features and curriculum sampling."""

import tempfile
import unittest
from pathlib import Path

from gymnasium import spaces
import numpy as np
import torch

from pick_place_sac.expert_robust import BoundedExplorationPolicy, ExpertFeatures, PlacementFeatures, actor_mean
from pick_place_sac.train_robust_expert import DemoBatches


class RobustExpertTests(unittest.TestCase):
    def test_features_keep_original_contract_and_remain_finite(self):
        source = torch.zeros(2, 44)
        source[1, 27:34] = torch.tensor([.5, -.6, .8, .3, .1, .9, .44])
        extractor = ExpertFeatures(spaces.Box(-4.0, 4.0, shape=(44,), dtype=np.float32))
        result = extractor(source)
        self.assertEqual(result.shape, (2, 56))
        torch.testing.assert_close(result[:, :44], source)
        self.assertTrue(result.isfinite().all())
        self.assertNotEqual(result[0, -4].item(), result[1, -4].item())

    def test_training_draws_only_the_levels_admitted(self):
        with tempfile.TemporaryDirectory() as folder:
            archive = Path(folder) / "demo.npz"
            obs = np.repeat(np.arange(4, dtype=np.float32)[:, None], 44, axis=1)
            np.savez(archive, obs=obs, action=obs[:, :6],
                     tier=np.array([-1, 0, 1, 3]), phase=np.array([0, 1, 2, 3]))
            dataset = DemoBatches([archive], 26711)
            first, _ = dataset.draw(128)
            self.assertEqual(set(first[:, 0].tolist()), {0., 1.})
            dataset.set_stage(2)
            final, action = dataset.draw(128)
            self.assertEqual(set(final[:, 0].tolist()), {0., 1., 2., 3.})
            torch.testing.assert_close(final[:, :6], action)

    def test_rotated_footprint_takes_more_lateral_clearance(self):
        source = torch.zeros(2, 44)
        source[:, 29] = .010 / .09
        source[:, 33] = torch.tensor([1., -1.])
        extractor = PlacementFeatures(spaces.Box(-4.0, 4.0, shape=(44,), dtype=np.float32))
        result = extractor(source)
        self.assertEqual(result.shape, (2, 59))
        self.assertGreater(result[0, -1].item(), 0)
        self.assertLess(result[1, -1].item(), 0)

    def test_bounded_exploration_does_not_change_the_actor_mean(self):
        obs = spaces.Box(-4.0, 4.0, shape=(44,), dtype=np.float32)
        act = spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)
        policy = BoundedExplorationPolicy(obs, act, lambda _: 1e-4, net_arch=[8, 8])
        sample = torch.zeros(1, 44)
        with torch.no_grad():
            policy.actor.log_std.weight.zero_()
            policy.actor.log_std.bias.fill_(2.0)
            mean, log_std, _ = policy.actor.get_action_dist_params(sample)
            torch.testing.assert_close(actor_mean(policy.actor, sample), mean)
            torch.testing.assert_close(log_std.exp(), torch.full((1, 6), .028))


if __name__ == "__main__":
    unittest.main()
