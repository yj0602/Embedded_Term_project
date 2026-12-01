"""Privileged measurements for scoring and diagnostic replay."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GraspMeasurement:
    pregrasp_distance: float
    grasp_distance: float
    tilt: float
    yaw_error: float
    opening: float
    clearance: float
    cube_shift: float
    bilateral: bool
    airborne: bool


def measure(env, initial_xy, config, info=None):
    cube = env._cube
    if info is None:
        center, bottom = env.robot.cube_geometry()
        forces = env.robot.contacts()
    else:
        placement = info["placement"]
        center, bottom = placement["cube_center_m"], placement["cube_lowest_m"]
        forces = placement
    tcp = env.robot.eef_position()
    rotation = env.robot.eef_rotation()
    cube_rotation = env._base_rotation().T @ env.data.geom_xmat[cube].reshape(3, 3)
    cube_yaw = np.arctan2(cube_rotation[1, 0], cube_rotation[0, 0])
    lateral = rotation[:2, 2]
    relative_yaw = np.arctan2(lateral[1], lateral[0]) - cube_yaw
    yaw_error = abs((relative_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)
    radial = np.arctan2(center[1], center[0])
    orientation = radial + (cube_yaw - radial + np.pi / 4) % (np.pi / 2) - np.pi / 4
    xy = center[:2] - config["grasp_offset_m"] * np.array([np.cos(orientation), np.sin(orientation)])
    heights = env.surface_z_m + np.array([config["pregrasp_height_m"], config["grasp_height_m"]])
    threshold = env.controller.config["success"]["bilateral_and_floor_force_n"]
    return GraspMeasurement(
        float(np.linalg.norm(tcp - [*xy, heights[0]])),
        float(np.linalg.norm(tcp - [*xy, heights[1]])),
        float(np.arccos(np.clip(-rotation[2, 0], -1, 1))), float(yaw_error),
        float(env.controller.joint_positions()[-1]), float(bottom - env.surface_z_m),
        float(np.linalg.norm(center[:2] - initial_xy)),
        bool(min(forces["fixed_n"], forces["moving_n"]) >= threshold),
        bool(forces["floor_n"] < threshold),
    )
