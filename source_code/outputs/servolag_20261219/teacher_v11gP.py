"""Reference teacher v11gP = v11gC deciding from where the robot is going (demonstrations / DAgger labels only).

With the servo response lag of the second 12/19 measurement (real_servo.py, first-order, lift 140 ms ... roll
220 ms) v11gC drops (dev 36000-36009: 0.02:6:0.045:1 6/10, 0.04:6:0.07:1.4 3/10): it reads the actual (late)
pose and keeps adding increments to a sent target that is already ahead, so the TCP overshoots (C on the robot:
the gripper runs 8-10 mm past the grasp point while descending and pushes the cube).
Change: every geometric quantity (TCP, jaw yaw, tilt, lateral, height; for a held cube the cube shifted with the
TCP) is evaluated at the pose the servos settle to, FK(sent target + sag); contacts, gripper and tracker stay actual.
With the 12/19 action base (increments on the sent target) this is consistent: the base and the judged pose are the
same target. With no lag or sag the settle pose equals the sent target, which the stiff simulator servos track
within ~10 ms.
"""
import mujoco

import teacher_v11gC as base


class ReferenceTeacher(base.ReferenceTeacher):
    def state(self):
        env, c = self.env, self.env.controller
        lag = getattr(env, "_servo_lag", None)
        sent = lag.sent_target() if lag is not None else env.data.ctrl[c.actuators].copy()
        settle = sent + (lag.sag if lag is not None else 0.0)
        actual_tcp = env.robot.eef_position().copy()
        meas = super().state()
        qpos = env.data.qpos
        idx = c.qpos_index[:5]
        saved = qpos[idx].copy()
        qpos[idx] = settle[:5]
        mujoco.mj_kinematics(env.model, env.data)
        try:
            s = super().state()
        finally:
            qpos[idx] = saved
            mujoco.mj_kinematics(env.model, env.data)
        for k in ("bilateral", "grip", "placed", "cube_square"):
            s[k] = meas[k]
        if s["bilateral"] and s["grip"] < .2:
            shift = s["tcp"] - actual_tcp
            s["center"] = meas["center"] + shift
            s["bottom"] = meas["bottom"] + shift[2]
            s["clearance"] = meas["clearance"] + shift[2]
            s["to_target"] = meas["to_target"] - shift[:2]
        else:
            for k in ("center", "bottom", "clearance", "to_target"):
                s[k] = meas[k]
        return s
