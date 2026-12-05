"""Learned 33D to 6D policy, with optional internal sensor/action history."""

from collections import deque

import numpy as np
import torch
from torch import nn


WINDOW = 12
HISTORY_FEATURES = 48
STUDENT_CONTRACT = "pick-place-obs33-action6-v1"
CONTEXTS = ("legacy", "long", "transport", "transport12")
LONG_OFFSETS = (44, 33, 25, 19, 14, 10, 7, 5, 3, 2, 1, 0)


class SensorMemory:
    def __init__(self, transport=False):
        self.transport = transport
        self.reset()

    def reset(self):
        self.last_cube = np.zeros(4, dtype=np.float32)
        self.last_tcp = np.zeros(3, dtype=np.float32)
        self.age = 0
        self.seen = False
        self.grasp_tcp = None
        self.estimate = np.zeros(2, dtype=np.float32)
        self.transporting = False
        self.detached = False

    def update(self, obs, previous_action):
        if obs[30] > .5:
            self.last_cube[:] = obs[24:28]
            self.last_tcp[:] = obs[18:21]
            self.seen = True
            self.age = 0
            self.grasp_tcp = None
            self.estimate[:] = obs[24:26]
            self.transporting = self.detached = False
        else:
            self.age += 1
            if self.transport and self.seen and not self.detached:
                self.advance_estimate(obs)
        displacement = obs[18:21] - self.last_tcp if self.seen else np.zeros(3)
        cube = self.last_cube.copy()
        if self.transport:
            cube[:2] = self.estimate
        return np.concatenate((obs, cube, displacement, [min(self.age / 175, 1.), self.seen],
                               previous_action)).astype(np.float32)

    def advance_estimate(self, obs):
        # Grip/height are measured proxies. The geometry is a hypothesis for
        # the actor; a missed grasp or slip can invalidate the hypothesis.
        tcp = obs[18:21]
        if self.grasp_tcp is None:
            if obs[5] < -.69 and obs[17] < -.69:
                self.grasp_tcp = tcp.copy()
            return
        if obs[5] > -.42:
            self.detached = self.transporting
            self.grasp_tcp = None
            return
        self.transporting |= tcp[2] - self.grasp_tcp[2] > .10
        if self.transporting:
            # The current profile uses identical XY normalization for TCP
            # and the camera plane. Yaw stays at the last visual measurement.
            self.estimate[:] = np.clip(self.last_cube[:2] + tcp[:2] - self.grasp_tcp[:2], -1, 1)


class HistoryBuffer:
    def __init__(self, context):
        if context not in CONTEXTS:
            raise ValueError(f"Unknown student context {context}")
        self.offsets = LONG_OFFSETS if context in ("long", "transport") else tuple(range(WINDOW-1, -1, -1))
        self.memory = SensorMemory(transport=context in ("transport", "transport12"))
        self.frames = deque(maxlen=self.offsets[0]+1)

    def append(self, obs, previous_action):
        row = self.memory.update(obs, previous_action)
        if not self.frames:
            self.frames.extend([row] * self.frames.maxlen)
        else:
            self.frames.append(row)
        return np.asarray([self.frames[-1-i] for i in self.offsets])


class StudentNetwork(nn.Module):
    def __init__(self, history, context="legacy"):
        super().__init__()
        self.history = history
        self.context = context
        if history:
            self.encoder = nn.Sequential(nn.Linear(HISTORY_FEATURES, 96), nn.LayerNorm(96), nn.SiLU())
            self.recurrent = nn.GRU(96, 96, batch_first=True)
        self.head = nn.Sequential(nn.Linear(192 if history else 33, 192), nn.LayerNorm(192), nn.SiLU(),
                                  nn.Linear(192, 160), nn.SiLU(), nn.Linear(160, 6))

    def forward(self, x):
        if self.history:
            x = self.encoder(x)
            _, h = self.recurrent(x)
            x = torch.cat((x[:, -1], h[0]), dim=-1)
        return self.head(x)


class StudentPolicy:
    """Each predict call sees only the standard sensor vector and prior policy outputs."""

    def __init__(self, network):
        self.network = network.eval()
        self.reset()

    def reset(self):
        self.history = HistoryBuffer(self.network.context)
        self.previous = np.zeros(6, dtype=np.float32)

    @property
    def frames(self):
        return self.history.frames

    @torch.inference_mode()
    def predict(self, obs):
        x = np.asarray(obs, dtype=np.float32)
        if x.shape != (33,) or not np.isfinite(x).all():
            raise ValueError("Expected 33 finite sensor values")
        if self.network.history:
            x = self.history.append(x, self.previous)
        self.previous = self.network(torch.from_numpy(x[None])).tanh()[0].numpy()
        return self.previous.copy()


def load_student(path):
    archive = torch.load(path, weights_only=True, map_location="cpu")
    contract = archive["contract"]
    if contract == STUDENT_CONTRACT:
        network = StudentNetwork(archive["history"], archive.get("context", "legacy"))
    else:
        from .student_expanded import EXPANDED_CONTRACT, ExpandedStudentNetwork, FeatureProfile

        if contract != EXPANDED_CONTRACT:
            raise ValueError("Unsupported student observation/action contract")
        network = ExpandedStudentNetwork(FeatureProfile(**archive["feature_profile"]), archive["context"])
    network.load_state_dict(archive["state"])
    return StudentPolicy(network)
