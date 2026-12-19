"""An absolute gripper action head for a frozen six-action simulation expert."""

from collections import deque

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class GripperHead(nn.Module):
    def __init__(self, weight, bias, width=16):
        super().__init__()
        self.register_buffer("original_weight", weight.detach().clone())
        self.register_buffer("original_bias", bias.detach().clone())
        self.features = nn.Linear(weight.shape[-1], width)
        self.extra_weight = nn.Parameter(torch.zeros(1, width))

    def forward(self, latent):
        weights = torch.cat((self.original_weight, self.extra_weight), dim=-1)
        features = torch.cat((latent, F.silu(self.features(latent))), dim=-1)
        return F.linear(features, weights, self.original_bias).squeeze(-1)


class FrozenGripperPolicy:
    """Both learned outputs see only the current expert observation."""

    def __init__(self, base, head):
        self.base = base
        self.head = head.eval()

    @torch.inference_mode()
    def predict(self, observation, deterministic=True):
        action, state = self.base.predict(observation, deterministic=deterministic)
        actor = self.base.actor
        obs, _ = actor.obs_to_tensor(observation)
        latent = actor.latent_pi(actor.extract_features(obs, actor.features_extractor))
        action = action.copy()
        action[..., 5] = self.head(latent).tanh().cpu().numpy().reshape(action.shape[:-1])
        return action, state


PRESERVE, BLOCK, OPEN, HOLD = range(4)


class ReleaseLabels:
    """Causal annotation for replayed physical trajectories, used only for fitting."""

    def __init__(self):
        self.recent = deque(maxlen=6)  # Six sampled poses span 200 ms at 40 ms.
        self.last_closed = None
        self.detached = False

    def observe(self, *, gripper, lifted, carried, placed, intent, floor, margin_mm,
                tilt_deg, xy, aperture, robot_contact):
        self.recent.append((floor and margin_mm >= 1. and tilt_deg <= 10., np.array(xy)))
        settled = (len(self.recent) == self.recent.maxlen and all(ok for ok, _ in self.recent)
                   and np.max(np.ptp([p for _, p in self.recent], axis=0)) <= .0015)
        if lifted and gripper <= -.15 and robot_contact and not self.detached:
            self.last_closed = float(gripper)
        if intent and carried and aperture >= .54 and not robot_contact:
            self.detached = True
        if self.detached:
            if placed and settled:
                return HOLD, .99
            return PRESERVE, gripper
        if placed and intent and settled:
            return OPEN, .99
        if lifted and (gripper > -.35 or (intent and robot_contact)) and not settled:
            target = gripper if gripper <= 0. else max(-.45, self.last_closed or -.15)
            return BLOCK, target
        return PRESERVE, gripper
