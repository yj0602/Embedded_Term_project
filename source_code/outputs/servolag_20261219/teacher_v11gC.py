"""Reference teacher v11gC = teacher_v11g for the 12/19 action base (xyz_reference: command) under real servo
conditions (real_servo.py: sensing lag, deadband, lift sag). Demonstrations / DAgger labels only.

With XYZ increments on the last sent target the v11g decisions (read from simulator truth, no sensing lag) act as an
integrator and absorb the lift sag. Two hysteresis bands are added (one idea: do not switch back on the boundary):
  - rise: once started (too low to move sideways), rise until HOVER_H - 4 mm before aligning again. Without it,
    with a deadband the teacher alternated align (forward, the rate caps sink the TCP below HOVER_H - 16 mm) and
    rise every step and stayed 7.7 mm from the grasp point (dev 36000, 6 ticks);
  - lower: once lowering a held cube over the target, keep lowering while within 3 * XY_TOL (v11g returned to
    carry at XY_TOL and lifted the cube again).
  - elbow: while holding the cube, if the sent elbow target is within 0.04 rad of its limit, hold the target
    position and unwind the wrist flex (a sagging lift needs a higher target; at the far target the elbow then
    hits -1.69 rad and the IK rejects every command: dev 36000, sag 0.09 rad).
Decision logic otherwise teacher_v11.act with SQUARE False.
"""
import numpy as np

import teacher_v11 as base

GRIP_OPEN, GRIP_CLOSED, GRIP_RELEASE = base.GRIP_OPEN, base.GRIP_CLOSED, base.GRIP_RELEASE
FLEX_GUARD, GRASP_H, HOVER_H, CARRY_CLEAR = base.FLEX_GUARD, base.GRASP_H, base.HOVER_H, base.CARRY_CLEAR
XY_TOL, YAW_TOL, TILT_TOL = base.XY_TOL, base.YAW_TOL, base.TILT_TOL
ELBOW_MARGIN = .10   # rad from the elbow joint limit (.04: dev 36000 0:0:0 21/30, far-reach carries still sank)


class ReferenceTeacher(base.ReferenceTeacher):
    def __init__(self, env, **kwargs):
        # XYZ gain kept at v11g's 0.8: 0.5 / 0.3 did not help (dev 36019-36028, 0:0:0 3 and 5/10, 0.2:6:0.09 9 and 4/10).
        super().__init__(env, **kwargs)
        self.phase = None

    def act(self):
        s = self.state()
        tcp = s["tcp"]
        flex_now = self.env.controller.joint_positions()[3]
        action = np.zeros(6)
        held = s["bilateral"] and s["grip"] < .2
        prev = self.phase
        if s["placed"] and not held:
            phase = "retreat"
            action[:3] = self._xyz([0, 0, .06 - tcp[2]])
            action[5] = GRIP_RELEASE
        elif held:
            dist = np.linalg.norm(s["to_target"])
            if s["placed"] and dist < .004:
                phase = "release"
                action[5] = GRIP_RELEASE
            elif dist > .03 and s["clearance"] < .012:
                phase = "lift"
                action[:3] = np.clip(self._xyz([0, 0, CARRY_CLEAR + .004 - s["clearance"]]), -.15, .15)
                action[5] = GRIP_CLOSED
            elif dist > XY_TOL and not (prev in ("lower", "lower_unwind", "release") and dist < 3 * XY_TOL):
                phase = "carry"
                action[:3] = self._xyz([*s["to_target"], CARRY_CLEAR - s["clearance"]])
                action[:3] = np.clip(action[:3], -.2, .2)
                action[4] = -.035 if flex_now > 1.25 else 0.0
                action[5] = GRIP_CLOSED
            else:
                phase = "lower"
                action[:3] = self._xyz([*s["to_target"], -s["clearance"] - .002])
                action[5] = GRIP_CLOSED
        else:
            lateral, yaw_err, tilt = s["lateral"], s["yaw_err"], s["tilt"]
            height = tcp[2] - s["bottom"]
            closed_empty = s["grip"] < .2 and not s["bilateral"]
            upright = abs(tilt) < TILT_TOL or flex_now >= FLEX_GUARD
            ready = np.linalg.norm(lateral) < XY_TOL and abs(yaw_err) < YAW_TOL and upright
            rising = prev == "rise" and height < HOVER_H - .004
            if closed_empty and (height > GRASP_H + .004 or np.linalg.norm(lateral) > 2 * XY_TOL):
                phase = "reopen"
                action[:3] = self._xyz([0, 0, HOVER_H - height])
                action[5] = GRIP_OPEN
            elif height < GRASP_H + .004 and (s["grip"] < .2 or (height < GRASP_H + .0015
                                                                 and np.linalg.norm(lateral) < 3 * XY_TOL)):
                phase = "close"
                action[:3] = self._xyz([*lateral, 0])
                action[5] = GRIP_CLOSED
            elif abs(tilt) > 2 * TILT_TOL and flex_now < FLEX_GUARD:
                phase = "orient"
                action[5] = GRIP_OPEN
            elif rising or (height <= HOVER_H - .016 and np.linalg.norm(lateral) > 3 * XY_TOL):
                phase = "rise"
                action[:3] = self._xyz([0, 0, HOVER_H - height])
                action[5] = GRIP_OPEN
            elif height > HOVER_H - .016 and not ready:
                phase = "align"
                action[:3] = self._xyz([*lateral, HOVER_H - height])
                action[5] = GRIP_OPEN
            else:
                phase = "descend"
                action[:3] = self._xyz([*lateral, GRASP_H - height])
                action[5] = GRIP_OPEN
            action[3] = self._roll(yaw_err)
        if not held:
            action[4] = self._flex(s["tilt"])
        elif phase in ("carry", "lower"):
            # A sagging lift needs a higher target; near the target the elbow target then reaches its limit and the
            # IK rejects every command (flex included). Unwind the flex first with the target position held.
            lag = getattr(self.env, "_servo_lag", None)
            sent = lag.sent_target() if lag is not None else self.env.data.ctrl[self.env.controller.actuators]
            if sent[2] < self.env.controller.low[2] + ELBOW_MARGIN:
                phase += "_unwind"
                action[:3] = 0.0
                action[4] = -.08
        self.phase = phase
        return np.clip(action, -1, 1).astype(np.float32)


base.SQUARE = False
