"""Real-robot servo conditions for training randomization and evaluation (simulation only), following C's 12/19
measurements:
  - servo response (second 12/19 measurement, servo P gain 16 -> 32): the joints follow the command late by about
    pan / lift / flex 140 ms, elbow 160 ms, roll 220 ms (gripper: 180-200 ms in the first measurement). The lag fell
    with the higher P gain, so it is mostly the servos' own response, not late sensing: modelled as a first-order
    response per joint (time constant = BASE_TAU * response_scale; a first-order lag trails a ramp by its time
    constant; the simulator's own position servos trail by 0-12 ms);
  - sensing lag (kept small, 0-40 ms in training): the measured joints (q, qvel) and with them the FK TCP and approach axis reach the policy
    `lag_s` late (C: joints follow the command ~0.2 s late; train 150-250 ms). The observation's command field is
    the target just sent. The joints themselves follow the command without extra delay (C: "observe late, command
    as sent" matches the robot);
  - servo deadband: the five arm / wrist servos keep their last setpoint while |goal - q| < N ticks (4096/rev)
    and goals are rounded to whole ticks (C: >= 5 ticks; the elbow does not move on a 5-tick command). Same model
    as robust_20261210/servo_latency.py;
  - steady-state error: a servo settles at target + sag (C: shoulder_lift ~0.09 rad short of its target; in the
    simulator's joint convention that is a positive lift sag, TCP ~20 mm low near the cube).
The XYZ action base is the controller's (`xyz_reference` in the control file). With every condition zero nothing
is wrapped and the env is exactly as trained.
"""
from collections import deque

import numpy as np

TICK = 2 * np.pi / 4096
# Lift sag from gravity (C, P 32: 2 ticks at the ready pose, 22-31 ticks = 0.035-0.05 rad stopped in front of the
# cube). Simulator lift gravity torque: 0.125 N m at the ready pose, 0.66-0.72 N m at the hover poses; a stiction-
# like threshold fits both: sag = K_SAG * max(0, |tau_g| - TAU0) -> 0.003 rad and ~0.04 rad. Holding the cube adds
# torque and sag. Gravity's generalized force is -qfrc_bias (velocity terms included; small at these speeds).
K_SAG, TAU0 = .065, .08
BASE_TAU = np.array([.14, .14, .16, .14, .22, .20])   # pan, lift, elbow, flex, roll, gripper (s)


class RealServo:
    def __init__(self, env):
        self.env = env
        self.c = env.controller
        self.act = self.c.actuators
        self.dt = env.model.opt.timestep
        self.lag_s, self.lag_ticks, self.band, self.sag = 0.0, 0, 0.0, np.zeros(6)
        self.tau, self.filtered = np.zeros(6), None
        self.sag_gain, self.const_sag = 0.0, 0.0
        self.lift_dof = self.c.qvel_index[1]
        self.sent, self.hold = None, [None] * 5
        self.history = deque()
        self._apply, self._advance, self._reset = self.c.apply, env._advance_ticks, env.reset
        self._observe = env._observe
        env._servo_lag = self               # teachers read sent_target()
        self.c.apply = self.apply
        env._advance_ticks = self.advance
        env._observe = self.observe
        env.reset = self.reset

    @property
    def active(self):
        return (bool(self.lag_ticks) or bool(self.band) or bool(np.any(self.sag)) or bool(np.any(self.tau))
                or bool(self.sag_gain))

    def set(self, lag_s=0.0, deadband_ticks=0, lift_sag_rad=0.0, response_scale=0.0, sag_scale=0.0):
        """lift_sag_rad: constant lift sag; sag_scale: gravity-dependent lift sag, K_SAG * sag_scale."""
        """Call before env.reset()."""
        ticks = round(lag_s / self.dt)
        if lag_s < 0 or not np.isclose(lag_s, ticks * self.dt, atol=1e-9):
            raise ValueError("Lag must be a nonnegative whole number of physics ticks")
        self.lag_s, self.lag_ticks = float(lag_s), ticks
        self.band = deadband_ticks * TICK
        self.sag = np.zeros(6)
        self.const_sag = float(lift_sag_rad)
        self.sag[1] = self.const_sag
        self.tau = BASE_TAU * float(response_scale)
        self.sag_gain = K_SAG * float(sag_scale)

    def sent_target(self):
        if self.active and self.sent is not None:
            return self.sent.copy()
        return self.env.data.ctrl[self.act].copy()

    def _record(self):
        env = self.env
        self.history.append((env._physics_ticks or 0, self.c.joint_positions(),
                             env.data.qvel[self.c.qvel_index].copy(), env.robot.eef_position().copy(),
                             env.robot.eef_rotation()[:, 0].copy()))
        keep = self.lag_ticks + 2 * env._control_ticks + 2
        while len(self.history) > keep:
            self.history.popleft()

    def reset(self, **kwargs):
        self.sent, self.hold = None, [None] * 5
        self.history.clear()
        out = self._reset(**kwargs)
        self.sent = self.env.data.ctrl[self.act].copy()
        self.filtered = self.sent.copy()
        if self.active:
            self._record()
        return out

    def apply(self, action):
        if not self.active:
            return self._apply(action)
        ctrl = self.env.data.ctrl
        physical = ctrl[self.act].copy()
        ctrl[self.act] = self.sent                     # prior (and the command-based XYZ base) = last sent target
        command = self._apply(action)
        self.sent = ctrl[self.act].copy()
        ctrl[self.act] = physical
        return command

    def advance(self, n):
        if not self.active:
            return self._advance(n)
        env, ctrl = self.env, self.env.data.ctrl
        if self.sag_gain:
            g = -float(env.data.qfrc_bias[self.lift_dof])
            self.sag[1] = self.const_sag + self.sag_gain * np.sign(g) * max(0.0, abs(g) - TAU0)
        goal = self.sent + self.sag
        if np.any(self.tau):
            alpha = np.where(self.tau > 0, 1 - np.exp(-n * self.dt / np.maximum(self.tau, 1e-9)), 1.0)
            self.filtered = self.filtered + alpha * (goal - self.filtered)
            goal = self.filtered.copy()
        q = self.c.joint_positions()
        effective = goal.copy()
        if self.band:
            for j in range(5):
                g = np.round(goal[j] / TICK) * TICK
                if self.hold[j] is not None and abs(g - q[j]) < self.band:
                    effective[j] = self.hold[j]
                else:
                    effective[j] = self.hold[j] = g
        ctrl[self.act] = effective
        deadline = self._advance(n)
        self._record()
        return deadline

    def observe(self):
        if not self.active or self.sent is None or not self.history:
            return self._observe()
        env = self.env
        now = env._physics_ticks or 0
        sample = self.history[0]
        for item in self.history:                       # newest record at least lag_ticks old
            if item[0] <= now - self.lag_ticks:
                sample = item
            else:
                break
        _, q, qvel, tcp, approach = sample
        obs33 = env.observation.build(time_s=float(env.data.time), q=q, qvel=qvel, command=self.sent,
                                      tcp_xyz=tcp, approach_axis=approach, detector=env.detector)
        return env.features.update(obs33)


class RandomRealServo:
    """Per reset, independent draws, each condition 0 with p_zero: servo response scale U(0.7, 1.8) x BASE_TAU
    (lift 98-252 ms, roll 154-396 ms; C: 140-220 ms, first-order fits of C's P 32 log with 40 ms steps assumed:
    lift 280 ms, roll 280 ms, elbow / flex 60-80 ms + 120 ms dead time); dead time (late sensing) U(0, 80) ms;
    deadband U{5..7} ticks (8 ticks: the teacher grasps 6/30); gravity lift sag scale U(0.5, 1.5) (C: 0.035-0.05 rad
    in front of the cube, ~0.04 at scale 1). No constant sag."""

    def __init__(self, env, rng, lag=(0., .08), band=(5, 7), sag=(.5, 1.5), response=(.7, 1.8), p_zero=.25):
        self.servo = RealServo(env)
        self.rng, self.lag, self.band, self.sag, self.p_zero = rng, lag, band, sag, p_zero
        self.response = response
        self.last = (0.0, 0, 0.0, 0.0)
        self.draws = []
        inner = self.servo.reset

        def randomized_reset(**kwargs):
            z = lambda: self.rng.random() < self.p_zero  # noqa: E731
            lag = 0.0 if z() else round(float(self.rng.uniform(*self.lag)) / self.servo.dt) * self.servo.dt
            band = 0 if z() else int(self.rng.integers(self.band[0], self.band[1] + 1))
            sag = 0.0 if z() else float(self.rng.uniform(*self.sag))
            resp = 0.0 if z() else float(self.rng.uniform(*self.response))
            self.servo.set(lag, band, 0.0, resp, sag)
            self.last = (lag, band, sag, resp)
            self.draws.append(self.last)
            return inner(**kwargs)

        env.reset = randomized_reset


LOG_FIT = "0.04:6:0:1.3:1"   # fitted to C's 12/19 real-robot log (servo P 32); the condition sensor36_servo*_sac were evaluated in


def parse_condition(text):
    """"dead_time_s:deadband_ticks:const_lift_sag_rad[:response_scale[:gravity_sag_scale]]" -> RealServo.set arguments.
    "0:0:0" is the env as trained."""
    values = [float(v) for v in text.split(":")]
    if not 3 <= len(values) <= 5 or any(v < 0 for v in values) or values[1] != int(values[1]):
        raise ValueError(f"Bad servo condition {text!r}: lag:deadband:sag[:response[:gravity_sag]], all >= 0")
    lag, band, sag, response, gravity_sag = (values + [0.0, 0.0])[:5]
    return dict(lag_s=lag, deadband_ticks=int(band), lift_sag_rad=sag, response_scale=response,
                sag_scale=gravity_sag)


def attach(env, text):
    """Wrap env with the fixed servo condition `text` (no randomness: a Seed always gives the same trial).
    Returns the RealServo, or None for an all-zero condition (env unchanged)."""
    settings = parse_condition(text)
    if not any(settings.values()):
        return None
    servo = RealServo(env)
    servo.set(**settings)
    return servo
