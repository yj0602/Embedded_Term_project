"""Reference teacher v11 = v4 (teacher.py) + two changes found by the failure diagnosis of sensor36_wide_sac
(outputs/diag_place_20261209): the grasp 11 mm above the cube bottom (v4: 13 mm; half the student failures were
cubes slipping out of the jaws in the air, and in v9 a deeper grasp cut the pivoting) and the wrist turning the held
cube square to the target while carrying (a quarter were set down 1-5 mm over the edge with the cube 7-40 degrees
off square; v9 with / without squaring: 24/30 / 17/30). Demonstrations only, as v4.

v4 description:
State-feedback reference controller for demonstrations only (simulation; never part of the final policy).

The action is a function of the current simulator state, never of time or of a stored schedule, so it can label
any state a student visits (BC, and DAgger-style relabelling). It reads simulator truth (cube pose, TCP, jaw
contacts, tracker) because it is a teacher; the student still only sees sensor36.

Decisions (every step, from the state alone):
  released   cube placed and jaws open            -> rise, keep open
  held       both jaws on the cube, gripper closed -> lift to carry clearance, move the cube over the target,
                                                     lower it; open only after the tracker records `placed`
  otherwise  approach                              -> hover over the grasp point with the jaw yaw aligned, open
                                                     partly; descend when aligned; close at grasp height; if the
                                                     jaws closed on nothing, open and rise
Output: the project's 6 actions (xyz, wrist roll, wrist flex, gripper) in [-1, 1].
"""
import numpy as np

GRIP_OPEN, GRIP_CLOSED, GRIP_RELEASE = -.2, -1.0, 1.0   # closed target 0.055 rad < 0.075 on the cube: squeeze
FLEX_GUARD = 1.60    # wrist flex joint limit 1.658: stop straightening the tool near it
GRASP_H = .011       # TCP above the cube bottom when both jaws close (v4: .013)
HOVER_H = .048       # TCP above the cube bottom while aligning (demonstrations: 47-50 mm)
CARRY_CLEAR = .022   # cube bottom above the floor while carrying
XY_TOL, YAW_TOL, TILT_TOL = .0015, np.deg2rad(3), np.deg2rad(3)
XYZ_LIMIT = .3       # demonstrations stay within about 0.3; larger steps exceed the joint rate caps
SQUARE_TOL = np.deg2rad(3)
SQUARE = True        # teacher_v11g: False (grasp change only)
WRIST_LIMIT = .08    # roll / flex action bound (demonstrations: about 0.1); larger steps break the IK under the caps


class ReferenceTeacher:
    def __init__(self, env, gain=.8, roll_sign=1.0, flex_sign=1.0):  # signs checked on seed 36000
        self.env, self.gain, self.roll_sign, self.flex_sign = env, gain, roll_sign, flex_sign

    def state(self):
        env = self.env
        tcp, center, bottom, cube_yaw, lateral = env._geometry()
        rot = env.robot.eef_rotation()
        jaw_yaw = np.arctan2(rot[1, 2], rot[0, 2])
        # Align the jaws with the grasp face chosen by the environment (the face nearest the radial direction,
        # as _geometry places the grasp point), not with any face: a 90-degree mismatch lands a jaw on the cube.
        radial_c = np.arctan2(center[1], center[0])
        grasp_yaw = radial_c + (cube_yaw - radial_c + np.pi / 4) % (np.pi / 2) - np.pi / 4
        yaw_err = (jaw_yaw - grasp_yaw + np.pi) % (2 * np.pi) - np.pi
        approach = rot[:, 0]                       # tool approach axis, (0, 0, -1) when vertical
        radial = tcp[:2] / max(np.linalg.norm(tcp[:2]), 1e-9)
        tilt = np.arctan2(float(approach[:2] @ radial), float(-approach[2]))
        contact = env.robot.contacts()
        threshold = env.controller.config["success"]["bilateral_and_floor_force_n"]
        cube_square = (cube_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4   # 0 when the cube is square to the target
        return dict(tcp=tcp, center=center, bottom=bottom, lateral=lateral, yaw_err=yaw_err, tilt=tilt,
                    cube_square=cube_square,
                    clearance=bottom - env.surface_z_m, grip=float(env.controller.joint_positions()[-1]),
                    bilateral=min(contact["fixed_n"], contact["moving_n"]) >= threshold,
                    to_target=env.target_center_xy_m - center[:2], placed=bool(env.tracker.placed))

    def _xyz(self, dxyz):
        a = self.gain * np.asarray(dxyz) / self.env.controller.xyz_scale
        return np.clip(a, -XYZ_LIMIT, XYZ_LIMIT)

    def _roll(self, yaw_err):
        return float(np.clip(-self.roll_sign * yaw_err / self.env.controller.max_step[4], -WRIST_LIMIT, WRIST_LIMIT))

    def _flex(self, tilt):
        a = float(np.clip(self.flex_sign * tilt / self.env.controller.max_step[3], -WRIST_LIMIT, WRIST_LIMIT))
        if a > 0 and self.env.controller.joint_positions()[3] > FLEX_GUARD:
            return 0.0
        return a

    def act(self):
        s = self.state()
        tcp = s["tcp"]
        action = np.zeros(6)
        held = s["bilateral"] and s["grip"] < .2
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
                phase = "lift"           # near the pick-up spot: lift straight up first, as the demonstrations do
                action[:3] = self._xyz([0, 0, CARRY_CLEAR + .004 - s["clearance"]])
                action[:3] = np.clip(action[:3], -.15, .15)
                action[5] = GRIP_CLOSED
            elif dist > XY_TOL or (SQUARE and abs(s["cube_square"]) > SQUARE_TOL):
                phase = "carry"
                action[3] = self._roll(s["cube_square"]) if SQUARE else 0.0   # turn the held cube square to the target
                action[:3] = self._xyz([*s["to_target"], CARRY_CLEAR - s["clearance"]])
                action[:2] = np.clip(action[:2], -.2, .2)
                action[2] = np.clip(action[2], -.2, .2)
                # Unwind the wrist flex toward the demonstrations' placing posture (flex about 1.28): keeping it
                # higher drives the elbow to its joint limit near the target and the IK is rejected.
                action[4] = -.035 if self.env.controller.joint_positions()[3] > 1.25 else 0.0
                action[5] = GRIP_CLOSED
            else:
                phase = "lower"
                action[:3] = self._xyz([*s["to_target"], -s["clearance"] - .002])
                action[5] = GRIP_CLOSED
        else:
            lateral, yaw_err, tilt = s["lateral"], s["yaw_err"], s["tilt"]
            height = tcp[2] - s["bottom"]
            closed_empty = s["grip"] < .2 and not s["bilateral"]
            upright = abs(tilt) < TILT_TOL or self.env.controller.joint_positions()[3] >= FLEX_GUARD
            ready = np.linalg.norm(lateral) < XY_TOL and abs(yaw_err) < YAW_TOL and upright
            if closed_empty and (height > GRASP_H + .004 or np.linalg.norm(lateral) > 2 * XY_TOL):
                phase = "reopen"
                action[:3] = self._xyz([0, 0, HOVER_H - height])
                action[5] = GRIP_OPEN
            elif height < GRASP_H + .004 and (s["grip"] < .2 or (height < GRASP_H + .0015
                                                                 and np.linalg.norm(lateral) < 3 * XY_TOL)):
                phase = "close"
                action[:3] = self._xyz([*lateral, 0])
                action[5] = GRIP_CLOSED
            elif abs(tilt) > 2 * TILT_TOL and self.env.controller.joint_positions()[3] < FLEX_GUARD:
                # Straighten the wrist first with the TCP held still (as the demonstrations do): moving the TCP
                # while strongly tilted asks for joint steps the rate caps cut unevenly, and the TCP sinks.
                phase = "orient"
                action[5] = GRIP_OPEN
            elif height > HOVER_H - .016 and not ready:
                phase = "align"
                action[:3] = self._xyz([*lateral, HOVER_H - height])
                action[5] = GRIP_OPEN
            elif height <= HOVER_H - .016 and np.linalg.norm(lateral) > 3 * XY_TOL:
                phase = "rise"            # too low to move sideways safely
                action[:3] = self._xyz([0, 0, HOVER_H - height])
                action[5] = GRIP_OPEN
            else:
                phase = "descend"
                action[:3] = self._xyz([*lateral, GRASP_H - height])
                action[5] = GRIP_OPEN
            action[3] = self._roll(yaw_err)
        # Keep the tool vertical while approaching. Once the cube is held, tolerate up to 15 degrees: reaching the
        # target with a vertical tool drives the wrist flex to its joint limit and the arm barely advances.
        if not held:
            action[4] = self._flex(s["tilt"])
        self.phase = phase
        return np.clip(action, -1, 1).astype(np.float32)

    # The sensor36 rollout interface: the observation is ignored, the teacher reads the simulator.
    def predict(self, obs, deterministic=True):
        return self.act(), None
