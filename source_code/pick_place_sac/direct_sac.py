"""Direct SAC from a freshly initialized actor and critic on sensor-derived inputs.

The actor sees only the 33 measured sensor values, its own previous actions and
causal summaries computed from them (``SensorFeatures``). Simulator truth enters
the reward (the existing ``ExpertPickPlaceEnv`` reward), the curriculum start
states, the promotion gates and the diagnostics. No behaviour-preservation loss,
no demonstration transitions in the replay buffer and no action substitution are
used: every training and evaluation action comes from the SAC actor.

Curriculum start states are snapshots of earlier trajectories of the existing
44D simulation expert on separate development seeds. The expert only decides
where a training episode begins; from the snapshot on, the actor chooses all six
actions. Evaluation of the full task always starts from the official ready pose.
"""

import argparse
from collections import Counter, deque
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import pickle
from pathlib import Path
import time

import gymnasium as gym
import mujoco
import numpy as np
import torch

from .observation import TopMaskDetector


CONTRACT = "pick-place-sensor33-direct-v3-action6"
FRAME_OFFSETS = (0, 1, 3)
FRAME_SIZE = 56
OBS_SIZE = FRAME_SIZE * len(FRAME_OFFSETS)
KINDS = ("official", "approach", "pregrasp", "grasped", "lifted", "carry", "place", "release")
KIND_STAGE = dict(official=0, approach=0, pregrasp=1, grasped=1, lifted=2, carry=2, place=3, release=3)
BASE_HORIZON = dict(official=125, approach=100, pregrasp=100, grasped=100, lifted=125, carry=125, place=150, release=100)
STATE_FIELDS = ("_physics_ticks", "_pending", "_failure", "_loaded_grip", "_bilateral_streak_ticks",
                "_released", "_aligned", "_steady_grasp", "tracker")
GRASP_OFFSET_M = 0.012
# Seeds: all >= 22000 and disjoint from 248xx/249xx/253xx/267xx/288xx/313xx/316xx used elsewhere.
POOL_TRAIN_FIRST = 52000
POOL_VALIDATION_FIRST = 53000
TRAIN_OFFICIAL_FIRST = 54000
INDEPENDENT_FIRST = 32000


REWARD_VERSION = "direct-phase-reward-v2"
# Pre-grasp readiness, taken from the 44D expert before its first cube contact (development seeds
# 55000-55039: lateral <= 3.4 mm, tilt <= 0.12 rad, |yaw| <= 0.057 rad, opening >= 0.165 rad, TCP 12-35 mm
# above the cube bottom) and from controlled physics: +6 mm lateral and +5 mm grasp height reduced holds;
# +0.17 rad wrist roll did not.
READY = dict(lateral_m=.005, tilt_rad=.20, yaw_rad=.17, grip_rad=.15, height_m=(.012, .045))
# The expert's first bilateral contact happens 12.5-14.3 mm above the cube bottom.
GRASP = dict(height_max_m=.017, lateral_m=.005)
# Environment terms that pull toward the cube centre or encode a different pre-grasp target.
REMOVED_TERMS = ("approach", "grasp_pose", "alignment", "grasp_timing")
SHAPING = dict(potential=.6, ready=3.0, early_contact=-1.5, push_per_m=-40.0, close_ready=1.5, close_wrong=-.5,
               quality_grasp=2.0, lift_hold_quality=3.0, lift_hold_other=1.0, open_target_rad=.20)


def fold_quarter(angle):
    return (angle + math.pi / 4) % (math.pi / 2) - math.pi / 4


class PhaseShaper:
    """Training reward by task phase, computed from simulator truth (never an actor input).

    The same function applies in every curriculum stage, so the replay keeps one
    reward definition. The stage gates read the flags kept here, so a gate and the
    reward it relies on use identical conditions.
    """

    def __init__(self, env):
        self.env = env
        self.s = None

    def measure(self):
        env = self.env
        tcp, center, bottom, cube_yaw, lateral = env._geometry()
        rotation = env.robot.eef_rotation()
        jaw = math.atan2(rotation[1, 2], rotation[0, 2])
        return dict(lateral=float(np.linalg.norm(lateral)), height=float(tcp[2] - bottom),
                    tilt=float(np.arccos(np.clip(-rotation[2, 0], -1, 1))), yaw=abs(fold_quarter(jaw - cube_yaw)),
                    grip=float(env.controller.joint_positions()[5]), cube_xy=np.asarray(center[:2], dtype=float).copy())

    @staticmethod
    def violations(g):
        lo, hi = READY["height_m"]
        return [name for name, ok in (
            ("lateral", g["lateral"] <= READY["lateral_m"]), ("tilt", g["tilt"] <= READY["tilt_rad"]),
            ("yaw", g["yaw"] <= READY["yaw_rad"]), ("open", g["grip"] >= READY["grip_rad"]),
            ("height", lo <= g["height"] <= hi)) if not ok]

    @staticmethod
    def potential(g):
        # Hover about 44 mm above the cube bottom while laterally off, descend to 14 mm once over the grasp point.
        target = .014 + .030 * float(np.clip((g["lateral"] - READY["lateral_m"]) / .010, 0, 1))
        opening = max(0., SHAPING["open_target_rad"] - g["grip"]) / .05 if g["height"] < .040 else 0.
        return -(g["lateral"] / .010 + abs(g["height"] - target) / .020 + max(0., g["tilt"] - .10) / .10
                 + max(0., g["yaw"] - .05) / .12 + opening)

    def reset(self):
        g = self.measure()
        self.s = dict(spawn=g["cube_xy"], ready=False, contact=False, early_contact=False, grasped=False,
                      quality=False, streak=0, lift_hold=False, phi=self.potential(g), shift=0.0,
                      first_contact=None, first_bilateral=None, closest=None, ready_step=None, t=0)

    def state(self):
        return deepcopy(self.s)

    def load(self, state):
        self.s = deepcopy(state)

    @staticmethod
    def brief(g):
        return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in g.items() if k != "cube_xy"}

    def step(self, info, action, env_reward):
        s, env = self.s, self.env
        s["t"] += 1
        terms = info.get("reward_terms", {})
        base = env_reward - sum(float(terms.get(k, 0.)) for k in REMOVED_TERMS)
        g = self.measure()
        out = {}
        touched = bool(info["touched_cube"])
        if not s["grasped"]:
            phi = self.potential(g)
            out["pregrasp_potential"] = SHAPING["potential"] * (phi - s["phi"])
            s["phi"] = phi
            if not s["contact"] and not touched:
                missing = self.violations(g)
                if s["closest"] is None or len(missing) < len(s["closest"]["violations"]):
                    s["closest"] = dict(step=s["t"], violations=missing, geometry=self.brief(g))
                if s.get("min_lateral") is None or g["lateral"] < s["min_lateral"]["geometry"]["lateral"]:
                    s["min_lateral"] = dict(step=s["t"], violations=missing, geometry=self.brief(g))
                if not s["ready"] and not missing:
                    s["ready"], s["ready_step"] = True, s["t"]
                    out["ready_bonus"] = SHAPING["ready"]
            if touched and not s["contact"]:
                s["contact"] = True
                s["first_contact"] = dict(step=s["t"], ready_before=s["ready"], geometry=self.brief(g),
                                          jaw_only=not any("object_cube" in str(p) for p in info["interference"]))
                if not s["ready"]:
                    s["early_contact"] = True
                    out["early_contact"] = SHAPING["early_contact"]
            shift = float(np.linalg.norm(g["cube_xy"] - s["spawn"]))
            out["push"] = SHAPING["push_per_m"] * max(0., shift - s["shift"])
            s["shift"] = max(s["shift"], shift)
            closure = (1 - float(action[5])) / 2
            close_ok = (s["ready"] and g["lateral"] <= GRASP["lateral_m"] and g["height"] <= GRASP["height_max_m"]
                        and g["tilt"] <= READY["tilt_rad"])
            elapsed = info["decision_physics_ticks"] * env.model.opt.timestep
            out["closing"] = elapsed * closure * (SHAPING["close_ready"] if close_ok else SHAPING["close_wrong"])
            if info["bilateral_physics_ticks"] > 0:
                s["grasped"] = True
                s["quality"] = bool(s["ready"] and g["height"] <= GRASP["height_max_m"]
                                    and g["lateral"] <= GRASP["lateral_m"])
                s["first_bilateral"] = dict(step=s["t"], quality=s["quality"], geometry=self.brief(g),
                                            cube_shift_mm=1e3 * shift)
                out["grasp_quality"] = SHAPING["quality_grasp"] * s["quality"]
        full = info["bilateral_physics_ticks"] == info["decision_physics_ticks"]
        airborne = info["lifted"] and full and info["minimum_clearance_m"] >= .010
        s["streak"] = s["streak"] + 1 if airborne else 0
        if s["streak"] >= 15 and not s["lift_hold"]:
            s["lift_hold"] = True
            out["lift_hold"] = SHAPING["lift_hold_quality"] if s["quality"] else SHAPING["lift_hold_other"]
        return base + sum(out.values()), out

    def flags(self):
        s = self.s
        return dict(ready=s["ready"], early_contact=s["early_contact"], quality_grasp=s["quality"],
                    lift_hold=s["lift_hold"], stable_lift=s["quality"] and s["lift_hold"])


STAGES = (
    dict(name="pregrasp_ready", gate="ready", threshold=.70,
         weights=dict(official=.5, approach=.5), eval_kinds=("official", "approach")),
    dict(name="grasp_lift", gate="stable_lift", threshold=.60,
         weights=dict(pregrasp=.45, grasped=.10, approach=.20, official=.25), eval_kinds=("pregrasp",)),
    dict(name="carry", gate="carried", threshold=.60,
         weights=dict(lifted=.30, carry=.20, pregrasp=.25, approach=.10, official=.15), eval_kinds=("lifted",)),
    dict(name="place_release", gate="success", threshold=.60,
         weights=dict(place=.25, release=.10, carry=.15, lifted=.15, pregrasp=.20, official=.15), eval_kinds=("place",)),
    dict(name="full_task", gate="success", threshold=.80,
         weights=dict(official=.50, pregrasp=.15, lifted=.10, carry=.10, place=.10, approach=.05), eval_kinds=("official",)),
)


def horizon(kind, stage):
    if stage >= len(STAGES) - 1 and kind == "official":
        return 750
    return min(750, BASE_HORIZON[kind] + 75 * max(0, stage - KIND_STAGE[kind]))


class FastTopMaskDetector(TopMaskDetector):
    """The same mask as ``TopMaskDetector`` with fewer ray casts.

    A ray that misses the cube's bounding sphere can never report the cube, so it
    cannot enter the mask. Only rays crossing that sphere are cast. The detected
    pose is identical; the cube position is used only for this culling.
    """

    def __init__(self, env, config):
        super().__init__(env, config)
        self.radius = math.sqrt(3) * env.cube_side_length_m / 2 + 1e-4

    def _mask(self, uv, origin, rotation):
        rays = self._directions(uv, rotation)
        relative = self.env.data.geom_xpos[self.object_id] - origin
        unit = rays / np.linalg.norm(rays, axis=1, keepdims=True)
        along = unit @ relative
        keep = (along > 0) & (relative @ relative - along ** 2 <= self.radius ** 2)
        if not keep.any():
            return uv[:0]
        selected = np.ascontiguousarray(rays[keep])
        ids = np.empty(len(selected), dtype=np.int32)
        depth = np.empty(len(selected), dtype=np.float64)
        mujoco.mj_multiRay(self.env.model, self.env.data, origin, selected.ravel(), self.visible_groups,
                           True, -1, ids, depth, None, len(selected), 2.0)
        return uv[keep][ids == self.object_id]


@dataclass(frozen=True)
class FeatureProfile:
    """Constants of the sensor normalization. All are calibration values on hardware."""
    workspace: tuple
    joint_low: tuple
    joint_high: tuple
    surface_z_m: float
    target_xy: tuple
    period_s: float

    @classmethod
    def from_env(cls, env):
        c = env.controller
        return cls(tuple(tuple(map(float, a)) for a in c.workspace), tuple(map(float, c.low)),
                   tuple(map(float, c.high)), float(env.surface_z_m), tuple(map(float, env.target_center_xy_m)),
                   float(env.control_period_s))


def _denorm(values, low, high):
    return low + (np.asarray(values, dtype=float) + 1) * (high - low) / 2


class SensorFeatures:
    """Causal features from the 33 sensor values and the previously applied action.

    The cube estimate latches the last valid camera detection. After the measured
    gripper closes near the latched estimate, it follows the measured TCP with the
    offset at closure until the measured gripper opens. This is a hypothesis, not a
    measurement: a slip invalidates it until the camera sees the cube again.
    """

    def __init__(self, profile):
        self.profile = profile
        self.ws = np.asarray(profile.workspace)
        self.low = np.asarray(profile.joint_low)
        self.high = np.asarray(profile.joint_high)
        self.target = np.asarray(profile.target_xy)
        self.reset()

    def reset(self):
        self.seen = False
        self.follow = False
        self.estimate = np.zeros(2)
        self.yaw4 = 0.0
        self.offset = np.zeros(2)
        self.since = 0
        self.frames = deque(maxlen=max(FRAME_OFFSETS) + 1)

    def state(self):
        return deepcopy((self.seen, self.follow, self.estimate, self.yaw4, self.offset, self.since, self.frames))

    def load(self, state):
        self.seen, self.follow, self.estimate, self.yaw4, self.offset, self.since, self.frames = deepcopy(state)

    def frame(self, obs, previous_action):
        obs = np.asarray(obs, dtype=np.float32)
        previous_action = np.asarray(previous_action, dtype=np.float32)
        if obs.shape != (33,) or previous_action.shape != (6,) or not np.isfinite(obs).all():
            raise ValueError("Expected 33 finite sensor values and 6 previous actions")
        q = _denorm(obs[:6], self.low, self.high)
        command = _denorm(obs[12:18], self.low, self.high)
        tcp = _denorm(obs[18:21], self.ws[:, 0], self.ws[:, 1])
        if obs[30] > .5:
            self.estimate = _denorm(obs[24:26], self.ws[:2, 0], self.ws[:2, 1])
            self.yaw4 = float(np.arctan2(obs[26], obs[27]))
            self.seen, self.since = True, 0
            if self.follow:
                self.offset = self.estimate - tcp[:2]
        else:
            self.since += 1
            if self.follow:
                self.estimate = tcp[:2] + self.offset
        height = tcp[2] - self.profile.surface_z_m
        grip, grip_command = q[5], command[5]
        if self.follow and (grip > .20 or grip_command > .30):
            self.follow = False
        elif (not self.follow and self.seen and grip < .12 and grip_command < .15
              and np.linalg.norm(self.estimate - tcp[:2]) < .03 and height < .04):
            self.follow, self.offset = True, self.estimate - tcp[:2]
        known = float(self.seen)
        yaw = self.yaw4 / 4
        radial = math.atan2(self.estimate[1], self.estimate[0])
        grasp_yaw = radial + (yaw - radial + math.pi / 4) % (math.pi / 2) - math.pi / 4
        grasp = self.estimate - GRASP_OFFSET_M * np.array([math.cos(grasp_yaw), math.sin(grasp_yaw)])
        skew = 4 * (yaw - q[0] - q[4])
        values = np.r_[
            obs, previous_action,
            known * (self.estimate - tcp[:2]) / .03, known * (grasp - tcp[:2]) / .03,
            known * math.sin(self.yaw4), known * math.cos(self.yaw4),
            known * math.sin(skew), known * math.cos(skew),
            (self.target - tcp[:2]) / .10, known * (self.target - self.estimate) / .10,
            height / .03, (grip - grip_command) / .20,
            known, min(self.since / 50, 1.), float(self.follow),
        ]
        return np.clip(values, -4, 4).astype(np.float32)

    def update(self, obs, previous_action):
        row = self.frame(obs, previous_action)
        if not self.frames:
            self.frames.extend([row] * self.frames.maxlen)
        else:
            self.frames.append(row)
        return np.concatenate([self.frames[-1 - o] for o in FRAME_OFFSETS])


class DirectPolicy:
    """Deployment interface: ``reset()`` per episode, then ``predict(obs33) -> action6``."""

    def __init__(self, model, profile):
        self.model = model
        self.features = SensorFeatures(profile)
        self.reset()

    @classmethod
    def load(cls, path, device="cpu"):
        from stable_baselines3 import SAC

        model = SAC.load(path, device=device)
        if getattr(model, "direct_contract", None) != CONTRACT:
            raise ValueError("Not a direct sensor SAC policy")
        return cls(model, FeatureProfile(**{k: _tuples(v) for k, v in model.direct_profile.items()}))

    def reset(self):
        self.features.reset()
        self.previous = np.zeros(6, dtype=np.float32)

    def predict(self, obs):
        x = self.features.update(obs, self.previous)
        action, _ = self.model.predict(x, deterministic=True)
        self.previous = np.clip(action, -1, 1).astype(np.float32)
        return self.previous.copy()


def _tuples(value):
    return tuple(_tuples(v) for v in value) if isinstance(value, (list, tuple)) else value


@dataclass
class Snapshot:
    kind: str
    seed: int
    step: int
    physics: dict
    env_state: dict
    camera: tuple
    features: tuple
    shaper: dict
    previous: np.ndarray
    obs: np.ndarray


def capture(env, features, shaper, previous, obs, kind="live", seed=-1, step=-1):
    d = env.data
    physics = dict(qpos=d.qpos.copy(), qvel=d.qvel.copy(), act=d.act.copy(), ctrl=d.ctrl.copy(),
                   qacc_warmstart=d.qacc_warmstart.copy(), time=float(d.time))
    camera = env.observation
    return Snapshot(kind, seed, step, physics, {k: deepcopy(getattr(env, k)) for k in STATE_FIELDS},
                    deepcopy((camera._next_sample, camera._last_seen, camera._detection)),
                    features.state(), shaper.state(), np.asarray(previous, dtype=np.float32).copy(), obs.copy())


def restore(env, features, shaper, snapshot):
    d = env.data
    for key, value in snapshot.physics.items():
        if key == "time":
            d.time = value
        else:
            getattr(d, key)[:] = value
    mujoco.mj_forward(env.model, d)
    for key, value in snapshot.env_state.items():
        setattr(env, key, deepcopy(value))
    camera = env.observation
    camera._next_sample, camera._last_seen, camera._detection = deepcopy(snapshot.camera)
    features.load(snapshot.features)
    shaper.load(snapshot.shaper)
    return snapshot.previous.copy(), snapshot.obs.copy()


class CurriculumEnv(gym.Env):
    """One MuJoCo environment. The start distribution and horizon follow the stage.

    The reward (``PhaseShaper``) is the same function in every stage, so replayed
    transitions keep their meaning across promotions. Horizon cuts are
    truncations (bootstrapped); the official 30 s deadline, success and failure
    are terminal.
    """

    metadata = {"render_modes": []}

    def __init__(self, env, pool, stage=0, seed=0):
        super().__init__()
        self.env = env
        self.pool = pool
        self.features = SensorFeatures(FeatureProfile.from_env(env))
        self.shaper = PhaseShaper(env)
        self.observation_space = gym.spaces.Box(-4, 4, shape=(OBS_SIZE,), dtype=np.float32)
        self.action_space = env.action_space
        self.rng = np.random.default_rng(seed)
        self.next_official = TRAIN_OFFICIAL_FIRST
        self.stage = stage
        self.kind, self.t, self.limit = "official", 0, BASE_HORIZON["official"]
        self.previous = np.zeros(6, dtype=np.float32)

    def set_stage(self, stage):
        self.stage = int(stage)

    def choose_kind(self):
        weights = {k: w for k, w in STAGES[self.stage]["weights"].items() if k == "official" or self.pool.get(k)}
        kinds = list(weights)
        p = np.asarray([weights[k] for k in kinds])
        return kinds[self.rng.choice(len(kinds), p=p / p.sum())]

    def reset_official(self, seed, spawn=None):
        _, info = self.env.reset(seed=seed, options={"diagnostic_spawn": spawn} if spawn is not None else None)
        self.features.reset()
        self.shaper.reset()
        self.previous = np.zeros(6, dtype=np.float32)
        return self.features.update(self.env.sensor(), self.previous), info

    def advance(self, action):
        """Apply one action; return the sensor-feature observation, training reward and raw info."""
        action = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        _, env_reward, terminated, truncated, info = self.env.step(action)
        self.previous = action
        obs = self.features.update(self.env.sensor(), action)
        reward, extra = self.shaper.step(info, action, env_reward)
        info = dict(info, env_reward=float(env_reward), shaping=extra, direct=self.shaper.flags())
        return obs, float(reward), bool(terminated or truncated), info

    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        kind = options.get("kind") or self.choose_kind()
        self.kind, self.t = kind, 0
        self.limit = options.get("horizon", horizon(kind, self.stage))
        if kind == "official":
            start = options.get("seed")
            if start is None:
                start, self.next_official = self.next_official, self.next_official + 1
            obs, info = self.reset_official(start, options.get("spawn"))
            self.start = dict(kind=kind, seed=start, spawn=info["initial_spawn"])
        else:
            snapshot = options.get("snapshot") or self.pool[kind][self.rng.integers(len(self.pool[kind]))]
            self.previous, obs = restore(self.env, self.features, self.shaper, snapshot)
            self.start = dict(kind=kind, seed=snapshot.seed, step=snapshot.step)
        return obs, dict(self.start)

    def step(self, action):
        obs, reward, end, info = self.advance(action)
        self.t += 1
        info.update(start_kind=self.kind, stage=self.stage)
        return obs, reward, end, (not end) and self.t >= self.limit, info

    def capture_live(self, obs):
        return (capture(self.env, self.features, self.shaper, self.previous, obs),
                dict(kind=self.kind, t=self.t, limit=self.limit, start=deepcopy(getattr(self, "start", None)),
                     rng=deepcopy(self.env.np_random.bit_generator.state)))

    def restore_live(self, saved):
        snapshot, extra = saved
        self.previous, _ = restore(self.env, self.features, self.shaper, snapshot)
        self.kind, self.t, self.limit, self.start = extra["kind"], extra["t"], extra["limit"], extra["start"]
        self.env.np_random.bit_generator.state = extra["rng"]


# ---------------------------------------------------------------- start pool

def phase_steps(rows):
    """First step indices of each recorded milestone in an expert rollout."""
    first = {}
    for i, row in enumerate(rows):
        for key in ("ready", "contact", "steady_grasp", "lifted", "carried", "placed", "released", "is_success"):
            if row[key] and key not in first:
                first[key] = i
    return first


def candidate_windows(first, n):
    windows = {}
    if "ready" in first:
        windows["approach"] = (8, first["ready"])
        windows["pregrasp"] = (first["ready"], first.get("contact", n))
    if first.get("is_success") is not None:
        if "steady_grasp" in first and "lifted" in first:
            windows["grasped"] = (first["steady_grasp"], first["lifted"])
        if "lifted" in first and "carried" in first:
            windows["lifted"] = (first["lifted"], min(first["lifted"] + 8, first["carried"]))
            windows["carry"] = (first["lifted"] + 8, first["carried"])
        if "carried" in first and "placed" in first:
            windows["place"] = (first["carried"], first["placed"])
        if "placed" in first and "released" in first:
            windows["release"] = (first["placed"], first["released"])
    return {k: (a, b) for k, (a, b) in windows.items() if b > a}


def expert_rollout(cenv, teacher, seed, cap, rng):
    """Run the 44D expert once; capture one snapshot per curriculum kind."""
    env = cenv.env
    obs, info = cenv.reset_official(seed)
    expert_obs = env._observe()
    states, rows = [], []
    for _ in range(cap):
        states.append(capture(env, cenv.features, cenv.shaper, cenv.previous, obs, seed=seed))
        action, _ = teacher.predict(expert_obs, deterministic=True)
        obs, _, end, info = cenv.advance(action)
        expert_obs = env._observe()
        rows.append(dict(ready=info["direct"]["ready"], contact=bool(info["touched_cube"]),
                         steady_grasp=info["steady_grasp"], lifted=info["lifted"], carried=info["carried"],
                         placed=info["placed"], released=info["released"], is_success=info["is_success"]))
        if end:
            break
    first = phase_steps(rows)
    chosen = {}
    for kind, (a, b) in candidate_windows(first, len(rows)).items():
        # The state at index i precedes the action of step i, i.e. follows step i-1.
        step = int(rng.integers(a, b)) + 1
        if step < len(states):
            snapshot = states[step]
            snapshot.kind, snapshot.step = kind, step
            chosen[kind] = snapshot
    return chosen, dict(seed=seed, steps=len(rows), success=bool(rows and rows[-1]["is_success"]),
                        end=info["end_reason"], first=first, gates=cenv.shaper.flags(),
                        first_contact=cenv.shaper.s["first_contact"], first_bilateral=cenv.shaper.s["first_bilateral"])


def build_pool(cenv, teacher, first_seed, count, cap, rng, log=print):
    pool, report = {k: [] for k in KINDS if k != "official"}, []
    for seed in range(first_seed, first_seed + count):
        chosen, row = expert_rollout(cenv, teacher, seed, cap, rng)
        for kind, snapshot in chosen.items():
            pool[kind].append(snapshot)
        row["kinds"] = sorted(chosen)
        report.append(row)
        log(f"pool seed {seed} success={row['success']} steps={row['steps']} gates={row['gates']} kinds={row['kinds']}")
    return pool, report


# ---------------------------------------------------------------- evaluation

GATE_KEYS = ("approach", "ready", "early_contact", "quality_grasp", "lift_hold", "stable_lift", "steady_grasp",
             "lifted", "carried", "placed", "released", "is_success")


def run_episode(cenv, act, options, record=True):
    """One deterministic evaluation episode with per-step actions and gate diagnostics."""
    obs, start = cenv.reset(options=options)
    env = cenv.env
    flags = dict.fromkeys(GATE_KEYS, False)
    total, env_total, steps, actions, shaping = 0.0, 0.0, 0, [], Counter()
    drops = 0
    info = {"end_reason": "", "physics_time_s": float(env.data.time)}
    while True:
        action = np.clip(np.asarray(act(obs), dtype=np.float32), -1, 1)
        obs, reward, terminated, truncated, info = cenv.step(action)
        actions.append(action)
        total += reward
        env_total += info["env_reward"]
        shaping.update(info["shaping"])
        steps += 1
        tcp, _, _, _, lateral = env._geometry()
        flags["approach"] |= bool(np.linalg.norm(lateral) <= .025 and tcp[2] >= env.surface_z_m + .010)
        for key in ("steady_grasp", "lifted", "carried", "placed", "released", "is_success"):
            flags[key] |= bool(info[key])
        for key, value in info["direct"].items():
            flags[key] = bool(value)
        drops += int(info["contact_loss_events"] > 0)
        if terminated or truncated:
            break
    s = cenv.shaper.s
    row = dict(start, **flags, steps=steps, reward=total, env_reward=env_total,
               shaping={k: float(v) for k, v in shaping.items()}, drop_steps=drops,
               end=info["end_reason"] or "horizon", time_s=float(info["physics_time_s"]),
               hold_s=float(env.tracker.longest_hold_s), ready_step=s["ready_step"],
               closest_pre_contact=s["closest"], min_lateral_pre_contact=s.get("min_lateral"),
               first_contact=s["first_contact"],
               first_bilateral=s["first_bilateral"], cube_shift_mm=1e3 * s["shift"])
    a = np.asarray(actions)
    row["action_mean"], row["action_std"] = a.mean(0).tolist(), a.std(0).tolist()
    return row, a


def evaluate_cases(cenv, act, cases):
    rows, traces = [], []
    for options in cases:
        row, trace = run_episode(cenv, act, options)
        rows.append(row)
        traces.append(trace)
    return dict(n=len(rows), counts={k: int(sum(r[k] for r in rows)) for k in GATE_KEYS}, episodes=rows), traces


def official_cases(split, count=10):
    from .train_robust_expert import DEVELOPMENT, HOME

    if split == "central":
        cases = HOME
    elif split == "development":
        cases = DEVELOPMENT[:count]
    elif split == "independent":
        cases = [(INDEPENDENT_FIRST + i, None) for i in range(count)]
    else:
        raise ValueError(split)
    return [dict(kind="official", seed=s, spawn=spawn, horizon=750) for s, spawn in cases]


# ---------------------------------------------------------------- training

def to_json(value):
    if isinstance(value, dict):
        return {str(k): to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def write_json(path, value, mode="w"):
    with Path(path).open(mode, encoding="utf-8") as stream:
        json.dump(to_json(value), stream, indent=2 if mode == "w" else None, allow_nan=False)
        if mode == "a":
            stream.write("\n")


def source_digest():
    package = Path(__file__).parent
    return sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in sorted(package.glob("*.py")))).hexdigest()


def actor_vector(model):
    return torch.cat([p.detach().flatten() for p in model.actor.parameters()]).clone()


def critic_vector(model):
    return torch.cat([p.detach().flatten() for p in model.critic.parameters()]).clone()


class Trainer:
    def __init__(self, args, cenv, model, run_dir, state=None):
        from stable_baselines3.common.callbacks import BaseCallback

        self.args, self.cenv, self.model, self.run_dir = args, cenv, model, run_dir
        size = model.replay_buffer.buffer_size
        self.state = state or dict(stage=0, best_gate=[0.0] * len(STAGES), passes=0, stale=0, evaluations=0,
                                   promotions=[], stop="")
        if state is None:
            self.replay_kind = np.full(size, -1, dtype=np.int8)
            self.replay_phase = np.full(size, -1, dtype=np.int8)
        else:
            saved = np.load(run_dir / "replay_tags.npz")
            self.replay_kind, self.replay_phase = saved["kind"], saved["phase"]
        self.initial_actor = actor_vector(model) if state is None else torch.load(
            run_dir / "initial_actor.pt", weights_only=True)
        if state is None:
            torch.save(self.initial_actor, run_dir / "initial_actor.pt")
        self.last_actor, self.last_critic = actor_vector(model), critic_vector(model)
        self.window = self.new_window()
        trainer = self

        class Hook(BaseCallback):
            def _on_step(self):
                return trainer.on_step(self.locals)

        self.hook = Hook()

    @staticmethod
    def new_window():
        return dict(actions=[], episodes=[], returns=Counter(), started=time.monotonic(), steps=0)

    def on_step(self, local):
        info = local["infos"][0]
        pos = self.model.replay_buffer.pos
        self.replay_kind[pos] = KINDS.index(info["start_kind"])
        flags = info["direct"]
        phase = (5 if info["placed"] else 4 if info["carried"] else 3 if info["lifted"] else
                 2 if info["grasped"] else 1 if flags["ready"] else 0)
        self.replay_phase[pos] = phase
        w = self.window
        w["actions"].append(np.asarray(local["actions"][0], dtype=np.float32))
        w["steps"] += 1
        w["returns"]["current"] += float(local["rewards"][0])
        w["returns"]["env"] += float(info["env_reward"])
        if local["dones"][0]:
            w["episodes"].append(dict(kind=info["start_kind"], ret=w["returns"]["current"], env_ret=w["returns"]["env"],
                                      **flags, steady=info["steady_grasp"], lifted=info["lifted"],
                                      carried=info["carried"], placed=info["placed"], success=info["is_success"],
                                      end=info["end_reason"] or "horizon"))
            w["returns"]["current"] = w["returns"]["env"] = 0.0
        return True

    # -- evaluation on the same environment, state saved and restored around it
    def act(self, obs):
        action, _ = self.model.predict(obs, deterministic=True)
        return action

    def stage_cases(self, stage):
        cases = []
        for kind in STAGES[stage]["eval_kinds"]:
            if kind == "official":
                cases += [dict(kind="official", seed=s, spawn=spawn, horizon=horizon("official", stage))
                          for s, spawn in [(c["seed"], c["spawn"]) for c in official_cases("development")]]
            else:
                cases += [dict(kind=kind, snapshot=s, horizon=horizon(kind, stage)) for s in self.validation[kind]]
        return cases

    def evaluate(self, full=False):
        live = self.cenv.capture_live(self.model._last_obs[0])
        report = dict(steps=int(self.model.num_timesteps), stage=self.state["stage"],
                      stage_name=STAGES[self.state["stage"]]["name"])
        started = time.monotonic()
        traces = {}
        try:
            gates = {}
            for stage in range(self.state["stage"] + 1):
                result, actions = evaluate_cases(self.cenv, self.act, self.stage_cases(stage))
                gate = STAGES[stage]["gate"]
                key = "is_success" if gate == "success" else gate
                name = STAGES[stage]["name"]
                gates[name] = dict(rate=result["counts"][key] / max(result["n"], 1), gate_key=key, **result)
                traces.update({f"{name}_{i}": a for i, a in enumerate(actions)})
            report["gates"] = gates
            if full:
                report["official"] = {}
                for split in ("central", "development"):
                    result, actions = evaluate_cases(self.cenv, self.act, official_cases(split))
                    report["official"][split] = result
                    traces.update({f"official_{split}_{i}": a for i, a in enumerate(actions)})
        finally:
            self.cenv.restore_live(live)
        report["eval_seconds"] = time.monotonic() - started
        # Per-episode records (seed/start, gate flags, failure geometry, end reason) and action traces.
        detail = self.run_dir / "eval_episodes"
        detail.mkdir(exist_ok=True)
        steps = report["steps"]
        write_json(detail / f"eval_{steps}.json", dict(steps=steps, deterministic=True, gates=report["gates"],
                                                       official=report.get("official")))
        np.savez_compressed(detail / f"eval_{steps}_actions.npz", **traces)
        return report

    def entropy_probe(self, batch):
        """Policy noise on replayed observations (training distribution, stochastic actor)."""
        with torch.no_grad():
            actor = self.model.actor
            _, log_std, _ = actor.get_action_dist_params(batch.observations)
            _, log_prob = actor.action_log_prob(batch.observations)
        return dict(entropy_estimate=float(-log_prob.mean()), pre_tanh_std=float(log_std.exp().mean()),
                    pre_tanh_std_by_axis=log_std.exp().mean(0).tolist(),
                    target_entropy=float(self.model.target_entropy))

    def diagnostics(self):
        model = self.model
        actor, critic = actor_vector(model), critic_vector(model)
        w = self.window
        actions = np.asarray(w["actions"]) if w["actions"] else np.zeros((0, 6))
        by_kind = {}
        for row in w["episodes"]:
            k = by_kind.setdefault(row["kind"], Counter())
            k["episodes"] += 1
            k["return"] += row["ret"]
            k["env_return"] += row["env_ret"]
            for key in ("ready", "early_contact", "quality_grasp", "lift_hold", "stable_lift", "steady", "lifted",
                        "carried", "placed", "success"):
                k[key] += bool(row[key])
        for k in by_kind.values():
            k["mean_return"] = k["return"] / k["episodes"]
            k["mean_env_return"] = k["env_return"] / k["episodes"]
        size = model.replay_buffer.size()
        values = model.logger.name_to_value
        out = dict(
            actor_l2_from_init=float(torch.linalg.vector_norm(actor - self.initial_actor)),
            actor_l2_since_last=float(torch.linalg.vector_norm(actor - self.last_actor)),
            critic_l2_since_last=float(torch.linalg.vector_norm(critic - self.last_critic)),
            gradient_updates=int(model._n_updates), replay_size=int(size),
            replay_kinds={KINDS[i]: int(n) for i, n in zip(*np.unique(self.replay_kind[:size], return_counts=True))
                          if i >= 0},
            replay_phases={int(i): int(n) for i, n in zip(*np.unique(self.replay_phase[:size], return_counts=True))},
            action_mean=actions.mean(0).tolist() if len(actions) else None,
            action_std=actions.std(0).tolist() if len(actions) else None,
            train_episodes=by_kind, train_steps=w["steps"],
            steps_per_s=w["steps"] / max(time.monotonic() - w["started"], 1e-9),
            ent_coef=float(torch.exp(model.log_ent_coef.detach()).item()) if model.log_ent_coef is not None else None,
            losses={k: float(v) for k, v in values.items() if k.startswith("train/")},
        )
        if size >= 256:
            batch = model.replay_buffer.sample(256)
            with torch.no_grad():
                q = torch.cat(model.critic(batch.observations, batch.actions), dim=1)
                out["q_mean"], out["q_std"] = float(q.mean()), float(q.std())
                out["batch_reward_mean"] = float(batch.rewards.mean())
            out.update(self.entropy_probe(batch))
        self.last_actor, self.last_critic = actor, critic
        self.window = self.new_window()
        return out

    def checkpoint(self, tag):
        path = self.run_dir / "checkpoints" / f"direct_sac_{tag}.zip"
        self.model.save(path)
        return path

    def save_resume(self):
        resume = self.run_dir / "resume"
        resume.mkdir(exist_ok=True)
        self.model.save(resume / "model.zip")
        self.model.save_replay_buffer(resume / "replay.pkl")
        np.savez(self.run_dir / "replay_tags.npz", kind=self.replay_kind, phase=self.replay_phase)
        with (resume / "env_state.pkl").open("wb") as stream:
            pickle.dump(dict(rng=self.cenv.rng.bit_generator.state, next_official=self.cenv.next_official,
                             stage=self.cenv.stage), stream)
        write_json(resume / "state.json", dict(self.state, steps=int(self.model.num_timesteps)))

    def decide(self, report, diag):
        s = self.state
        stage = s["stage"]
        gates = report["gates"]
        current = gates[STAGES[stage]["name"]]["rate"]
        threshold = STAGES[stage]["threshold"]
        retained = all(gates[STAGES[i]["name"]]["rate"] >= STAGES[i]["threshold"] - .15 for i in range(stage))
        if current > s["best_gate"][stage] + 1e-9:
            s["best_gate"][stage], s["stale"] = current, 0
            self.checkpoint(f"best_stage{stage}")
        else:
            s["stale"] += 1
        s["passes"] = s["passes"] + 1 if current >= threshold and retained else 0
        decision = dict(current=current, threshold=threshold, retained=retained, passes=s["passes"])
        if s["passes"] >= self.args.confirmations and stage < len(STAGES) - 1:
            self.checkpoint(f"promoted_stage{stage}")
            s["promotions"].append(dict(stage=stage, steps=int(self.model.num_timesteps)))
            s["stage"], s["passes"], s["stale"] = stage + 1, 0, 0
            self.cenv.set_stage(s["stage"])
            decision["promoted_to"] = STAGES[s["stage"]]["name"]
        args = self.args
        if diag["gradient_updates"] > 1000 and diag["actor_l2_since_last"] < 1e-6:
            s["stop"] = "actor_static"
        elif not all(math.isfinite(v) for v in diag["losses"].values()):
            s["stop"] = "non_finite_loss"
        elif s["stale"] >= args.patience:
            s["stop"] = "plateau"
        return decision

    def run(self, total):
        args = self.args
        log = self.run_dir / "evaluations.jsonl"
        while self.model.num_timesteps < total and not self.state["stop"]:
            chunk = min(args.eval_every, total - self.model.num_timesteps)
            self.model.learn(total_timesteps=chunk, reset_num_timesteps=False, callback=self.hook,
                             log_interval=20, progress_bar=False)
            steps = int(self.model.num_timesteps)
            diag = self.diagnostics()
            self.state["evaluations"] += 1
            full = args.full_every > 0 and self.state["evaluations"] % args.full_every == 0
            report = self.evaluate(full=full)
            self.window["started"] = time.monotonic()  # training throughput excludes evaluation
            decision = self.decide(report, diag)
            row = dict(report, diagnostics=diag, decision=decision, wall_time=time.strftime("%Y-%m-%d %H:%M:%S"),
                       metric_types=dict(gates="deterministic evaluation (actor mean)",
                                         train_episodes="stochastic training episodes since the last evaluation"))
            row["gates"] = {k: {kk: vv for kk, vv in v.items() if kk != "episodes"} for k, v in row["gates"].items()}
            if full:
                row["official"] = {k: v["counts"] for k, v in report["official"].items()}
            write_json(log, row, mode="a")
            if full:
                write_json(self.run_dir / f"official_{steps}.json", report["official"])
            if steps % args.checkpoint_every < args.eval_every or steps >= total:
                self.checkpoint(str(steps))
            self.save_resume()
            rates = {k: round(v["rate"], 2) for k, v in report["gates"].items()}
            print(f"[{steps}] stage={STAGES[self.state['stage']]['name']} gates={rates} "
                  f"actorL2={diag['actor_l2_from_init']:.3f} q={diag.get('q_mean', 0):.2f} "
                  f"ent={diag['ent_coef']} sps={diag['steps_per_s']:.1f} decision={decision}", flush=True)
        self.checkpoint("final")
        write_json(self.run_dir / "final_state.json", dict(self.state, steps=int(self.model.num_timesteps)))


def make_env(control, calibration):
    from .student_pilot import PairedEnv

    cal = json.loads(Path(calibration).read_text(encoding="utf-8"))
    cal["transport_shaping"] = True
    env = PairedEnv(policy_config_path=control, calibration=cal)
    env.detector = FastTopMaskDetector(env, env.controller.config["observation"])
    return env


def train_main(args):
    from stable_baselines3 import SAC
    from stable_baselines3.common.logger import configure

    torch.set_num_threads(args.threads)
    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "checkpoints").mkdir()
    resume = args.resume
    if resume is not None and not (resume / "resume" / "model.zip").is_file():
        raise SystemExit(f"No resume state in {resume}")
    env = make_env(args.control, args.calibration)
    with closing(env):
        if resume is None:
            from .train_expert import load_expert
            from .pipeline import control_digest

            teacher = load_expert(args.teacher, control_digest(args.control))
            cenv = CurriculumEnv(env, {}, seed=args.seed)
            rng = np.random.default_rng(args.seed)
            started = time.monotonic()
            train_pool, train_report = build_pool(cenv, teacher, POOL_TRAIN_FIRST, args.pool_train, args.pool_cap, rng)
            validation_pool, validation_report = build_pool(cenv, teacher, POOL_VALIDATION_FIRST,
                                                            args.pool_validation, args.pool_cap, rng)
            with (run_dir / "start_pool.pkl").open("wb") as stream:
                pickle.dump(dict(train=train_pool, validation=validation_pool), stream)
            write_json(run_dir / "start_pool.json", dict(
                seconds=time.monotonic() - started, train=train_report, validation=validation_report,
                counts=dict(train={k: len(v) for k, v in train_pool.items()},
                            validation={k: len(v) for k, v in validation_pool.items()})))
            source_pool = run_dir
        else:
            previous = json.loads((resume / "run.json").read_text(encoding="utf-8"))
            if previous.get("reward_version") != REWARD_VERSION:
                # Replayed rewards were computed with another reward definition; do not mix them.
                raise SystemExit(f"Resume refused: replay reward {previous.get('reward_version')!r} != {REWARD_VERSION!r}")
            source_pool = Path(previous["pool_dir"])
            with (source_pool / "start_pool.pkl").open("rb") as stream:
                pools = pickle.load(stream)
            train_pool, validation_pool = pools["train"], pools["validation"]
        cenv = CurriculumEnv(env, train_pool, seed=args.seed)
        profile = FeatureProfile.from_env(env)
        write_json(run_dir / "run.json", dict(
            contract=CONTRACT, frame_offsets=FRAME_OFFSETS, frame_size=FRAME_SIZE, obs_size=OBS_SIZE,
            profile=asdict(profile), args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            reward_version=REWARD_VERSION, ready=READY, grasp=GRASP, removed_env_terms=REMOVED_TERMS,
            shaping=SHAPING, stages=STAGES, base_horizon=BASE_HORIZON, kind_stage=KIND_STAGE, pool_dir=str(source_pool),
            source_sha256=source_digest(), control_period_s=env.control_period_s,
            physics_timestep_s=env.model.opt.timestep, hardware_validated=False,
            seeds=dict(pool_train=POOL_TRAIN_FIRST, pool_validation=POOL_VALIDATION_FIRST,
                       train_official=TRAIN_OFFICIAL_FIRST, independent=INDEPENDENT_FIRST),
        ))
        if resume is None:
            model = SAC("MlpPolicy", cenv, device="cpu", seed=args.seed, verbose=0,
                        learning_rate=args.lr, buffer_size=args.buffer, learning_starts=args.learning_starts,
                        batch_size=args.batch, gamma=args.gamma, tau=0.005, ent_coef=args.ent_coef,
                        train_freq=1, gradient_steps=1, policy_kwargs=dict(net_arch=args.net),
                        replay_buffer_kwargs=dict(handle_timeout_termination=True))
            state = None
        else:
            model = SAC.load(resume / "resume" / "model.zip", env=cenv, device="cpu")
            model.load_replay_buffer(resume / "resume" / "replay.pkl")
            state = json.loads((resume / "resume" / "state.json").read_text(encoding="utf-8"))
            state.pop("steps", None)
            state["stop"] = ""
            state["stale"] = 0
            with (resume / "resume" / "env_state.pkl").open("rb") as stream:
                saved = pickle.load(stream)
            cenv.rng.bit_generator.state = saved["rng"]
            cenv.next_official = saved["next_official"]
            cenv.set_stage(state["stage"])
            for name in ("initial_actor.pt", "replay_tags.npz"):
                (run_dir / name).write_bytes((resume / name).read_bytes())
            write_json(run_dir / "resumed_from.json", dict(run=str(resume), steps=int(model.num_timesteps),
                                                           state=state))
        model.direct_contract = CONTRACT
        model.direct_profile = asdict(profile)
        model.set_logger(configure(str(run_dir / "sb3_log"), ["csv"]))
        trainer = Trainer(args, cenv, model, run_dir, state)
        trainer.validation = validation_pool
        trainer.run(int(model.num_timesteps) + args.steps if resume is not None else args.steps)


def eval_main(args):
    torch.set_num_threads(args.threads)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    env = make_env(args.control, args.calibration)
    with closing(env):
        cenv = CurriculumEnv(env, {})
        policy = DirectPolicy.load(args.policy)
        results = {}
        for split in args.splits:
            rows, traces = [], {}
            for i, case in enumerate(official_cases(split, args.count)):
                row, trace = run_policy_episode(cenv, policy, case)
                rows.append(row)
                traces[str(i)] = trace
                print(split, row["seed"], row["is_success"], row["time_s"], flush=True)
            results[split] = dict(n=len(rows), counts={k: int(sum(r[k] for r in rows)) for k in GATE_KEYS},
                                  episodes=rows)
            write_json(args.run_dir / f"{split}.json", results[split])
            np.savez_compressed(args.run_dir / f"{split}_actions.npz", **traces)
        write_json(args.run_dir / "summary.json", dict(policy=str(args.policy), sha256=sha256(
            Path(args.policy).read_bytes()).hexdigest(), deterministic=True,
            counts={k: v["counts"] for k, v in results.items()}))


def run_policy_episode(cenv, policy, case):
    """Full-task episode whose actions come from ``DirectPolicy.predict(obs33)`` (deployment path).

    The training wrapper only steps the physics and records gate diagnostics; the
    action is computed from the raw 33D sensor by the policy's own feature memory.
    """
    policy.reset()
    return run_episode(cenv, lambda _obs: policy.predict(cenv.env.sensor()), case)


def main():
    root = Path(__file__).resolve().parents[3] / "grasp_curriculum_20261201"
    teacher = root / "codex_placement_precision_20261202_182903" / "supervised_soft" / "policy_bc_300.zip"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "eval"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=teacher, help="44D expert, used only to create start states")
    parser.add_argument("--control", type=Path, default=teacher.parent / "policy_control.yaml")
    parser.add_argument("--calibration", type=Path,
                        default=root / "codex_full_task_20261202_105645" / "combined_wide.json")
    parser.add_argument("--resume", type=Path, help="Earlier run directory to continue from (new --run-dir)")
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=6, help="torch threads inside the single worker")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--buffer", type=int, default=500000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--ent-coef", default="auto_0.1")
    parser.add_argument("--net", type=int, nargs="+", default=[256, 256])
    parser.add_argument("--learning-starts", type=int, default=3000)
    parser.add_argument("--eval-every", type=int, default=10000)
    parser.add_argument("--full-every", type=int, default=4, help="Full 30 s official evaluation every N evaluations")
    parser.add_argument("--checkpoint-every", type=int, default=20000)
    parser.add_argument("--confirmations", type=int, default=2)
    parser.add_argument("--patience", type=int, default=10, help="Evaluations without stage-gate improvement")
    parser.add_argument("--pool-train", type=int, default=64)
    parser.add_argument("--pool-validation", type=int, default=16)
    parser.add_argument("--pool-cap", type=int, default=400)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--policy-control", type=Path)
    parser.add_argument("--splits", nargs="+", default=["central", "development"])
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()
    if args.mode == "train":
        train_main(args)
    else:
        if args.policy is None:
            parser.error("eval needs --policy")
        eval_main(args)


if __name__ == "__main__":
    main()
