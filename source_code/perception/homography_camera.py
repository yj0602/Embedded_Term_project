"""Experimental fixed-camera, 25 mm cube-top homography adapter."""

import json
from pathlib import Path

import cv2
import numpy as np


class HomographyCamera:
    def __init__(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))

        if data.get("frame_id") != "base_link":
            raise ValueError("Calibration frame must be base_link")

        if not np.isclose(data.get("cube_side_m", 0), 0.025):
            raise ValueError("Calibration requires a 25 mm cube")

        self.H = np.asarray(data["H"], dtype=np.float64)

        if self.H.shape != (3, 3) or not np.isfinite(self.H).all():
            raise ValueError("Invalid homography")

        if abs(np.linalg.det(self.H)) < 1e-12:
            raise ValueError("Singular homography")

        self.H_inv = np.linalg.inv(self.H)

        self.width = 640
        self.height = 480
        self.surface_z_m = 0.0
        self.cube_side_m = 0.025

    def world_at_z(self, uv, z):
        if not np.isclose(z, self.cube_side_m):
            raise ValueError("Homography is valid only at cube-top height")

        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 1, 2)
        xy = cv2.perspectiveTransform(uv, self.H).reshape(-1, 2)

        return np.column_stack(
            (xy, np.full(len(xy), self.cube_side_m))
        )

    def project(self, xyz):
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)

        if not np.allclose(xyz[:, 2], self.cube_side_m):
            raise ValueError("Projection requires cube-top height")

        xy = xyz[:, :2].reshape(-1, 1, 2)
        return cv2.perspectiveTransform(xy, self.H_inv).reshape(-1, 2)
