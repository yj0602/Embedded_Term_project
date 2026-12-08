"""Training reset poses and milestone targets for the pure Sensor36 SAC curriculum."""

import mujoco
import numpy as np


STAGES = {
    1: ("fixed_approach_grasp", "steady_grasp"),
    2: ("fixed_grasp_lift", "lifted"),
    3: ("fixed_pick_place", "is_success"),
    4: ("random_xy", "is_success"),
    5: ("random_xy_yaw", "is_success"),
}
FIXED_SPAWN = (.300, 0., 0.)
# TCP XY offset from the calibrated grasp point, height offset, flex, roll, and opening.
HAND_STARTS = {
    1: ((-.012, -.012), .01815, 1.45, .38, .45),
    2: ((0., 0.), .00215, 1.62, .047, .25),
}


def set_training_pose(env, stage):
    """Place the empty hand at reset and leave every subsequent command to SAC."""
    offset, dz, flex, roll, opening = HAND_STARTS[stage]
    ctl = env.controller
    reward = ctl.config["reward"]
    x, y, _ = FIXED_SPAWN
    xyz = (x - reward["grasp_offset_m"] + offset[0], y + offset[1],
           env.surface_z_m + reward["grasp_height_above_surface_m"] + dz)
    arm, residual, _ = env.robot.solve_position_ik(xyz, (flex, roll), arm_seed=[0., .60, -.45],
                                                   arm_limits=np.column_stack((ctl.low[:3], ctl.high[:3])))
    pose = np.r_[arm, flex, roll, opening]
    if residual > .001 or np.any(pose < ctl.low) or np.any(pose > ctl.high):
        raise ValueError(f"Unreachable Sensor36 stage {stage} training pose")
    env.data.qpos[ctl.qpos_index] = pose
    env.data.ctrl[ctl.actuators] = pose
    mujoco.mj_forward(env.model, env.data)
    _, state = env._state()
    if state["cube_other_contacts"] or env.robot.contacts()["interference"]:
        raise ValueError(f"Sensor36 stage {stage} training pose must be contact-free")
