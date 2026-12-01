"""Common measured inputs and an occlusion-aware simulated Top detector."""

from dataclasses import dataclass

import cv2
from gymnasium import spaces
import mujoco
import numpy as np


@dataclass(frozen=True)
class CubeDetection:
    plane_xy_m: np.ndarray
    yaw_rad: float
    # Asynchronous detectors report capture time on the episode clock.
    captured_at_s: float | None = None


class TopMaskDetector:
    """Cast image rays to emulate an ideal Top segmentation mask.

    Hit identity is used only to form the visible mask. Distances, cube pose,
    contact state and FK attachment do not enter the estimate. The visible mask
    is back-projected onto a calibrated plane at nominal cube-center height.
    """

    def __init__(self, env, config):
        self.env = env
        self.camera_id = env.model.camera("top_view").id
        self.object_id = env.model.geom("object_cube_geom").id
        nx, ny = config["coarse_resolution"]
        self.coarse = self._grid(-1, 1, -1, 1, nx, ny)
        self.pixel_step = np.array([2 / (nx - 1), 2 / (ny - 1)])
        self.refine_resolution = config["refine_resolution"]
        self.min_hits = config["min_mask_hits"]
        self.min_aspect = config["min_mask_aspect"]
        half_fov = np.deg2rad(env.model.cam_fovy[self.camera_id]) / 2
        self.camera_scale = np.tan(half_fov) * np.array([4 / 3, 1.0])
        # Cube, visible robot/work surface and workstation. Exclude collision proxies.
        self.visible_groups = np.array([1, 0, 1, 0, 1, 0], dtype=np.uint8)

    @staticmethod
    def _grid(x0, x1, y0, y1, nx, ny):
        x, y = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0, y1, ny))
        return np.column_stack((x.ravel(), y.ravel()))

    def _directions(self, uv, rotation):
        camera_rays = np.c_[uv * self.camera_scale, -np.ones(len(uv))]
        return np.ascontiguousarray(camera_rays @ rotation.T)

    def _mask(self, uv, origin, rotation):
        rays = self._directions(uv, rotation)
        ids = np.empty(len(rays), dtype=np.int32)
        depth = np.empty(len(rays), dtype=np.float64)
        mujoco.mj_multiRay(
            self.env.model, self.env.data, origin, rays.ravel(), self.visible_groups,
            True, -1, ids, depth, None, len(rays), 2.0,
        )
        return uv[ids == self.object_id]

    def detect(self):
        env = self.env
        origin = env.data.cam_xpos[self.camera_id]
        camera_rotation = env.data.cam_xmat[self.camera_id].reshape(3, 3)
        coarse = self._mask(self.coarse, origin, camera_rotation)
        if len(coarse) < 2:
            return None
        low = np.maximum(-1, coarse.min(axis=0) - self.pixel_step)
        high = np.minimum(1, coarse.max(axis=0) + self.pixel_step)
        fine = self._grid(low[0], high[0], low[1], high[1], self.refine_resolution, self.refine_resolution)
        hits = self._mask(fine, origin, camera_rotation)
        if len(hits) < self.min_hits:
            return None
        base_origin = env._world_to_base(origin)
        base_rays = self._directions(hits, camera_rotation) @ env._base_rotation()
        plane = env.surface_z_m + env.cube_side_length_m / 2
        intersection = base_origin + ((plane - base_origin[2]) / base_rays[:, 2])[:, None] * base_rays
        center, (width, height), angle = cv2.minAreaRect(np.ascontiguousarray(intersection[:, :2], dtype=np.float32))
        if min(width, height) <= 0 or min(width, height) / max(width, height) < self.min_aspect:
            return None
        return CubeDetection(np.array(center), float(np.deg2rad(angle)), float(env.data.time))


class PolicyObservation:
    """Normalize robot measurements, detector output, goal and episode clock."""

    SIZE = 33

    def __init__(self, controller, target_xy, max_time_s, config):
        self.controller = controller
        self.target_xy = np.asarray(target_xy)
        self.max_time_s = max_time_s
        self.config = config
        self.space = spaces.Box(-1, 1, shape=(self.SIZE,), dtype=np.float32)
        self.reset()

    def reset(self):
        self._next_sample = 0.0
        self._last_seen = None
        self._detection = None

    @staticmethod
    def _normalize(values, low, high):
        return 2 * (values - low) / (high - low) - 1

    def build(self, *, time_s, q, qvel, command, tcp_xyz, approach_axis, detector):
        cfg = self.config
        if time_s >= self._next_sample - 1e-9:
            detection = detector.detect()
            self._detection = None
            self._next_sample = time_s + cfg["sample_period_s"]
            if detection is not None:
                stamp = time_s if detection.captured_at_s is None else detection.captured_at_s
                if (
                    np.shape(detection.plane_xy_m) == (2,)
                    and np.isfinite([*detection.plane_xy_m, detection.yaw_rad, stamp]).all()
                    and 0 <= stamp <= time_s + 1e-9
                    and (self._last_seen is None or stamp >= self._last_seen)
                ):
                    self._detection = detection
                    self._last_seen = min(stamp, time_s)
        age_limit = cfg["age_limit_s"]
        age = age_limit if self._last_seen is None else time_s - self._last_seen
        ws = self.controller.workspace
        low, high = self.controller.low, self.controller.high
        valid = self._detection is not None and age < age_limit
        if valid:
            xy = self._normalize(self._detection.plane_xy_m, ws[:2, 0], ws[:2, 1])
            yaw = 4 * self._detection.yaw_rad
            cube = [*xy, np.sin(yaw), np.cos(yaw)]
        else:
            cube = [0.0] * 4
        result = np.r_[
            self._normalize(q, low, high),
            qvel / cfg["velocity_scale_rad_s"],
            self._normalize(command, low, high),
            self._normalize(tcp_xyz, ws[:, 0], ws[:, 1]),
            approach_axis,
            cube,
            self._normalize(self.target_xy, ws[:2, 0], ws[:2, 1]),
            float(valid), age / age_limit, (self.max_time_s - time_s) / self.max_time_s,
        ]
        return np.clip(result, -1, 1).astype(np.float32)
