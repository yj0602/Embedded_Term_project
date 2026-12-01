"""Derive the top-camera calibration from the Team A MuJoCo model, read-only."""
import math
import numpy as np

from .vision import Camera


def camera_from_pickplace_env(env, camera_name='top_view', width=640, height=480):
    """Return a base_link -> OpenCV camera model without inspecting cube state.

    MuJoCo camera axes use +X right, +Y up, -Z forward.  OpenCV uses +X right,
    +Y down, +Z forward, hence ``diag(1,-1,-1)`` below.
    """
    camera_id = env.model.camera(camera_name).id
    base_id = env.model.site('baseframe').id
    fovy = float(env.model.cam_fovy[camera_id])
    focal = .5 * height / math.tan(.5 * math.radians(fovy))
    K = np.array([[focal, 0., width / 2], [0., focal, height / 2], [0., 0., 1.]])
    world_R_camera = np.asarray(env.data.cam_xmat[camera_id], float).reshape(3, 3)
    world_R_base = np.asarray(env.data.site_xmat[base_id], float).reshape(3, 3)
    world_camera = np.asarray(env.data.cam_xpos[camera_id], float)
    world_base = np.asarray(env.data.site_xpos[base_id], float)
    base_R_world = world_R_base.T
    camera_origin_base = base_R_world @ (world_camera - world_base)
    R = np.diag([1., -1., -1.]) @ world_R_camera.T @ world_R_base
    return Camera(K, np.zeros(5), R, -R @ camera_origin_base, width, height,
                  surface_z_m=float(env.surface_z_m), cube_side_m=float(env.cube_side_length_m))
