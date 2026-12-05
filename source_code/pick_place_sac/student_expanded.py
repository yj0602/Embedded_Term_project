"""Versioned sensor feature expansion for the six-action student."""
from dataclasses import asdict, dataclass

import torch

from .student_policy import StudentNetwork


EXPANDED_CONTRACT = "pick-place-sensor33-feature45-action6-v2"
FEATURE_COUNT = 12


@dataclass(frozen=True)
class FeatureProfile:
    workspace: tuple
    grip_bounds: tuple
    grip_requests: tuple
    period_s: float
    surface_z_m: float

    @classmethod
    def from_controller(cls, controller, period_s, surface_z_m):
        return cls(tuple(tuple(map(float, axis)) for axis in controller.workspace),
                   (float(controller.low[5]), float(controller.high[5])),
                   tuple(map(float, controller.gripper_range)), float(period_s), float(surface_z_m))


def expand_sensor_history(history, profile):
    """Append 12 causal values to the latest 33D frame using the existing history."""
    now, before, old = history[:, -1], history[:, -2], history[:, -5]
    ws = now.new_tensor(profile.workspace)
    half = (ws[:, 1] - ws[:, 0]) / 2
    qlo, qhi = profile.grip_bounds
    rlo, rhi = profile.grip_requests
    angle = qlo + (now[:, 5]+1)*(qhi-qlo)/2
    request = rlo + (now[:, 47]+1)*(rhi-rlo)/2
    dt = 4*profile.period_s
    goal = (now[:, 28:30]-now[:, 33:35])*half[:2]
    prev_goal = (old[:, 28:30]-old[:, 33:35])*half[:2]
    known = now[:, 41] > .5
    known_old = old[:, 41] > .5
    relative = (now[:, 33:35]-now[:, 18:20])*half[:2]
    speed = (torch.linalg.vector_norm(prev_goal, dim=1) - torch.linalg.vector_norm(goal, dim=1))/dt
    reacquired = (now[:, 30] > .5) & (before[:, 30] <= .5) & (before[:, 41] > .5)
    innovation = torch.linalg.vector_norm((now[:, 24:26]-before[:, 33:35])*half[:2], dim=1)
    # A nominal sensor geometry, valid as a proxy while the object follows the TCP.
    bottom_above_surface = ws[2, 0] + (now[:, 20]+1)*half[2] - .010 - profile.surface_z_m
    return torch.cat((
        ((now[:, 17]-now[:, 5])*(qhi-qlo)/.4)[:, None],
        ((now[:, 5]-old[:, 5])*(qhi-qlo)/.4)[:, None],
        ((angle-request)/.2)[:, None],
        ((now[:, 20]-old[:, 20])*half[2]/(dt*.10))[:, None],
        relative * known[:, None]/.030,
        goal * known[:, None]/.060,
        (speed*(known & known_old)/.12)[:, None],
        (bottom_above_surface/.030)[:, None],
        (now[:, 40] * (175*profile.period_s/2.))[:, None],
        (innovation*reacquired/.025)[:, None],
    ), dim=1).clamp(-4., 4.)


class ExpandedStudentNetwork(StudentNetwork):
    """The shared GRU feeds a head whose first affine layer also sees 12 summaries."""

    def __init__(self, profile, context="transport12"):
        super().__init__(True, context)
        self.profile = profile
        self.sensor_weights = torch.nn.Linear(FEATURE_COUNT, self.head[0].out_features, bias=False)
        torch.nn.init.zeros_(self.sensor_weights.weight)

    @classmethod
    def from_legacy(cls, network, profile):
        if not network.history:
            raise ValueError("Expansion requires a history-enabled student")
        expanded = cls(profile, network.context)
        missing, unknown = expanded.load_state_dict(network.state_dict(), strict=False)
        if missing != ["sensor_weights.weight"] or unknown:
            raise RuntimeError("Unexpected difference in the expanded checkpoint")
        return expanded

    def forward(self, x):
        encoded = self.encoder(x)
        _, history = self.recurrent(encoded)
        merged = torch.cat((encoded[:, -1], history[0]), dim=-1)
        fused = self.head[0](merged) + self.sensor_weights(expand_sensor_history(x, self.profile))
        for layer in list(self.head)[1:]:
            fused = layer(fused)
        return fused

    def checkpoint_header(self):
        return dict(contract=EXPANDED_CONTRACT, history=True, context=self.context,
                    feature_profile=asdict(self.profile))

