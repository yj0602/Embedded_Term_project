"""Generate diverse, physical reset states for rate-limited student SAC."""

from copy import deepcopy
from dataclasses import dataclass

import mujoco
import numpy as np

from .action_control import Command
from .real_robot_ik import DRIVER_SPEED_LIMITS_RAD_S
from .student_carry import STATE_FIELDS, reset_start
from .student_sac import frame


STATE = mujoco.mjtState.mjSTATE_INTEGRATION


@dataclass
class RateStart:
    integration_state: np.ndarray
    env_state: dict
    camera: tuple
    history: object
    previous: np.ndarray
    rng: dict

    @classmethod
    def capture(cls, env, history, previous):
        state = np.empty(mujoco.mj_stateSize(env.model, STATE))
        mujoco.mj_getState(env.model, env.data, state, STATE)
        obs = env.observation
        return cls(state, {key: deepcopy(getattr(env, key)) for key in STATE_FIELDS},
                   deepcopy((obs._next_sample, obs._last_seen, obs._detection)), deepcopy(history),
                   previous.copy(), deepcopy(env.np_random.bit_generator.state))

    def restore(self, env):
        mujoco.mj_setState(env.model, env.data, self.integration_state, STATE)
        mujoco.mj_forward(env.model, env.data)
        for key, value in self.env_state.items():
            setattr(env, key, deepcopy(value))
        obs = env.observation
        obs._next_sample, obs._last_seen, obs._detection = deepcopy(self.camera)
        env.np_random.bit_generator.state = deepcopy(self.rng)
        return deepcopy(self.history), self.previous.copy()


def retime_targets(initial, targets, period, limits=None):
    """Sample a joint path under the proportional time scaling of its segments."""
    points = np.vstack((initial, targets))
    caps = (DRIVER_SPEED_LIMITS_RAD_S if limits is None else np.asarray(limits)) * period
    knots = np.r_[0., np.cumsum(np.maximum(1., np.max(np.abs(np.diff(points, axis=0)) / caps, axis=1)))]
    ticks = np.arange(1., np.ceil(knots[-1]) + 1.)
    commands = np.column_stack([np.interp(ticks, knots, angle) for angle in points.T])
    source = np.minimum(np.searchsorted(knots[1:], ticks), len(targets) - 1)
    if np.any(np.abs(np.diff(np.vstack((initial, commands)), axis=0)) > caps + 1e-9):
        raise RuntimeError("Retimed joint path exceeded the target rate bounds")
    return commands, source


def expert_path(env, expert, seed, spawn):
    obs, _ = env.reset(seed=seed, options={"diagnostic_spawn": spawn})
    ctl = env.controller
    initial = env.data.ctrl[ctl.actuators].copy()
    targets, actions = [], []
    for _ in range(400):
        action, _ = expert.predict(obs, deterministic=True)
        obs, _, term, trunc, info = env.step(action)
        targets.append(env.data.ctrl[ctl.actuators].copy())
        actions.append(action.copy())
        if term or trunc:
            if info["is_success"]:
                return initial, np.asarray(targets), np.asarray(actions)
            break
    return None


def curriculum_starts(env, path, seed, spawn):
    """Physics data collection only. The learned student acts after every restored start."""
    initial, targets, _ = path
    targets, _ = retime_targets(initial, targets, env.control_period_s)
    history, previous = reset_start(env, seed, spawn)
    ctl = env.controller
    np.testing.assert_array_equal(initial, env.data.ctrl[ctl.actuators])
    scratch = mujoco.MjData(env.model)
    original = ctl.apply
    chosen = {}
    best_pregrasp = np.inf
    try:
        for target in targets:
            tcp, _, bottom, _, lateral = env._geometry()
            q = ctl.joint_positions()
            tilt = np.arccos(np.clip(-env.robot.eef_rotation()[2, 0], -1, 1))
            xy = np.linalg.norm(lateral)
            vertical = abs(tcp[2] - bottom - .015)
            if (not env.tracker.grasped and q[5] >= .17 and xy < .023 and tilt < .45 and vertical < .019
                    and not env.robot.contacts()["robot_cube_contact"]):
                score = xy + vertical + .012 * tilt
                if score < best_pregrasp:
                    best_pregrasp = score
                    chosen["pregrasp"] = RateStart.capture(env, history, previous)
            frame(env, history, previous)
            # Replay a slew-compliant physical path strictly for generating the reset distribution.
            def apply(_action):
                env.data.ctrl[ctl.actuators] = target
                return Command(target, tcp, tcp, 0., True, 1., "curriculum_path")
            ctl.apply = apply
            # The restored history must hold the six-action equivalent of the target actually applied,
            # not the unrestricted teacher action that produced the original path.
            previous = action_for_target(env, scratch, target)
            _, _, term, trunc, info = env.step(previous)
            stable = env._bilateral_streak_ticks * env.model.opt.timestep >= .20 - 1e-9
            if "lift" not in chosen and info["lifted"] and stable:
                chosen["lift"] = RateStart.capture(env, history, previous)
            if "place" not in chosen and info["carried"] and stable and not info["placed"]:
                _, _, _, corners = env._physical_snapshot()
                margin = env.target_side_length_m / 2 - np.abs(corners[:, :2] - env.target_center_xy_m).max()
                if margin >= .001:
                    chosen["place"] = RateStart.capture(env, history, previous)
            if term or trunc:
                break
        return chosen, bool(info["is_success"]), float(env.data.time)
    finally:
        ctl.apply = original


def action_for_target(env, scratch, target):
    """Express a reference joint target in the ordinary six-action interface."""
    ctl = env.controller
    scratch.qpos[:] = env.data.qpos
    scratch.qpos[ctl.qpos_index] = target
    mujoco.mj_kinematics(env.model, scratch)
    tcp = env._world_to_base(scratch.site_xpos[env.robot.eef_site])
    prior = env.data.ctrl[ctl.actuators]
    spread = ctl.max_step
    return np.clip(np.r_[(tcp - env.robot.eef_position()) / ctl.xyz_scale,
                         (target[4] - prior[4]) / spread[4],
                         (target[3] - prior[3]) / spread[3],
                         np.interp(target[5], ctl.gripper_range, [-1., 1.])], -1, 1).astype(np.float32)


def verified_guidance(env, path, seed, spawn):
    """Collect labeled observations only when the actual rate-limited interface completes the full task."""
    initial, targets, _ = path
    targets, _ = retime_targets(initial, targets, env.control_period_s)
    history, previous = reset_start(env, seed, spawn)
    scratch = mujoco.MjData(env.model)
    observations, actions, phases = [], [], []
    for step in range(round(env.max_physics_time_s / env.control_period_s)):
        tracker = env.tracker
        phase = 4 if env._released else 3 if tracker.carried else 2 if tracker.lifted else 1 if tracker.grasped else 0
        observations.append(frame(env, history, previous))
        action = action_for_target(env, scratch, targets[min(step, len(targets) - 1)])
        actions.append(action)
        phases.append(phase)
        _, _, term, trunc, info = env.step(action)
        if term or trunc:
            if info["is_success"]:
                return np.asarray(observations), np.asarray(actions), np.asarray(phases)
            break
        previous = action
    return None


class PathProgress:
    """Pick the next reference point from the measured state instead of the clock.

    `features` holds one row per reference point, with row 0 the starting command. Distances are
    divided by `scale`. The reached index advances at most one point per decision, when the state
    is at least as close to the next point as to the reached one. While the state tracks the path this
    reproduces the clock. It skips ahead only when a later point is within `tolerance` and clearly
    closer. It waits while the state lags, and a stall limit keeps a blocked arm moving. The
    selector only labels data; the learned student acts in every evaluation.
    """

    def __init__(self, features, *, scale=1., tolerance=1., window=15, skip_margin=1 / 3, stall=8):
        self.scale = np.asarray(scale, dtype=float)
        self.features = np.asarray(features, dtype=float) / self.scale
        self.tolerance, self.window, self.skip_margin, self.stall = tolerance, window, skip_margin, stall
        self.reached, self.idle, self.distance = 0, 0, 0.

    def gap_to(self, index, state):
        return float(np.linalg.norm(self.features[index] - np.asarray(state) / self.scale))

    def next_index(self, state):
        last = len(self.features) - 1
        x = np.asarray(state) / self.scale
        current = float(np.linalg.norm(self.features[self.reached] - x))
        first = min(self.reached + 1, last)
        segment = self.features[first:min(last, self.reached + self.window) + 1]
        gaps = np.linalg.norm(segment - x, axis=1) if len(segment) else np.array([current])
        best = int(np.argmin(gaps))
        before = self.reached
        # Reached: the state is no farther from the next point than from the reached one. This
        # relative test tolerates small executed-action noise; skipping needs the absolute tolerance.
        if gaps[0] <= current:
            self.reached = first
        if gaps[best] <= self.tolerance and gaps[best] < min(gaps[0], current) - self.skip_margin:
            self.reached = first + best
        self.idle = 0 if self.reached != before else self.idle + 1
        if self.idle >= self.stall:
            self.reached, self.idle = first, 0
        self.distance = float(min(current, gaps.min()))
        return min(self.reached + 1, last)


# Task-space progress features: what the six actions command directly (TCP xyz, wrist flex/roll,
# gripper target). Joint-space distance fails after a perturbation because IK may reach the same
# TCP with a different arm configuration.
PROGRESS_SCALE = np.array([.004, .004, .004, .015, .015, .015])


def path_features(env, scratch, joints):
    ctl = env.controller
    rows = []
    for target in joints:
        scratch.qpos[:] = env.data.qpos
        scratch.qpos[ctl.qpos_index] = target
        mujoco.mj_kinematics(env.model, scratch)
        rows.append(np.r_[env._world_to_base(scratch.site_xpos[env.robot.eef_site]), target[3:6]])
    return np.asarray(rows)


def progress_state(env):
    ctl = env.controller
    q = ctl.joint_positions()
    return np.r_[env.robot.eef_position(), q[3], q[4], env.data.ctrl[ctl.actuators][5]]


class BurstNoise:
    """Occasional held offsets on the arm and wrist actions (optional white noise, off by default).

    Per-step white noise of the size of slow path increments made progress tracking a coin flip in
    the pilot, so the default perturbation is bursts only.
    """

    def __init__(self, seed, *, white=0., grip_white=0., start=.03, sigma=.30, length=(4, 10)):
        self.rng = np.random.default_rng(seed)
        self.white, self.grip_white, self.start, self.sigma, self.length = white, grip_white, start, sigma, length
        self.offset, self.left, self.bursts = np.zeros(6), 0, 0

    def __call__(self, active):
        noise = np.r_[self.rng.normal(0, self.white, 5), self.rng.normal(0, self.grip_white)]
        if self.left == 0 and active and self.rng.random() < self.start:
            self.offset = np.r_[self.rng.normal(0, self.sigma, 5), 0.]
            self.left = int(self.rng.integers(self.length[0], self.length[1] + 1))
            self.bursts += 1
        if self.left:
            noise += self.offset
            self.left -= 1
        return noise


def corrective_guidance(env, path, seed, spawn, *, noise=None, selector="progress"):
    """Label every visited state with the corrective action toward the reference path.

    `noise` perturbs only the executed action. The label stays the clean corrective action from
    the perturbed state. The student history records the executed action, as it would at
    deployment. The result counts as valid supervision only when the episode still succeeds.
    """
    initial, targets, _ = path
    targets, _ = retime_targets(initial, targets, env.control_period_s)
    history, previous = reset_start(env, seed, spawn)
    scratch = mujoco.MjData(env.model)
    joints = np.vstack((initial, targets))
    progress = PathProgress(path_features(env, scratch, joints), scale=PROGRESS_SCALE)
    observations, labels, phases, executed, deviation = [], [], [], [], []
    info = {}
    for step in range(round(env.max_physics_time_s / env.control_period_s)):
        tracker = env.tracker
        phases.append(4 if env._released else 3 if tracker.carried else 2 if tracker.lifted else 1 if tracker.grasped else 0)
        observations.append(frame(env, history, previous))
        state = progress_state(env)
        if selector == "progress":
            target = joints[progress.next_index(state)]
            deviation.append(progress.distance)
        else:
            clock = min(step + 1, len(joints) - 1)
            target = joints[clock]
            deviation.append(progress.gap_to(clock - 1, state))
        label = action_for_target(env, scratch, target)
        action = label if noise is None else np.clip(label + noise(not env._released), -1, 1).astype(np.float32)
        labels.append(label)
        executed.append(action)
        _, _, term, trunc, info = env.step(action)
        previous = action
        if term or trunc:
            break
    return dict(obs=np.asarray(observations), labels=np.asarray(labels), phases=np.asarray(phases),
                executed=np.asarray(executed), deviation=np.asarray(deviation), info=info,
                is_success=bool(info.get("is_success")), time_s=float(env.data.time),
                bursts=0 if noise is None else noise.bursts)
