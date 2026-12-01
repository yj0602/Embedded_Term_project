"""Week 12 policy observation from MuJoCo state and Top camera projections."""

from __future__ import annotations

from gymnasium import spaces
import numpy as np


IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
PIXEL_DISTANCE_SCALE = 200.0
OBSERVATION_GROUP_SIZES = {
    "joint_positions": 5,
    "moving_tip_pixel_uv": 2,
    "moving_tip_pixel_delta_uv": 2,
    "object_pixel_uv": 2,
    "object_pixel_delta_uv": 2,
    "object_minus_moving_tip_pixel_uv": 2,
    "object_to_target_pixel_direction": 2,
    "previous_action_xyz": 3,
    "object_target_visibility_age": 3,
    "pre_push_pixel_local_from_moving_tip": 2,
    "object_delta_pixel_local": 2,
    "phase_one_hot": 3,
    "target_pixel_uv": 2,
    "object_bbox_size": 2,
    "moving_tip_base_xy": 2,
    "object_to_target_pixel_distance": 1,
    "moving_tip_to_object_pixel_distance": 1,
}
OBSERVATION_SIZE = sum(OBSERVATION_GROUP_SIZES.values())


def normalize_pixel(uv: np.ndarray) -> np.ndarray:
    uv = np.asarray(uv, dtype=np.float64)
    return np.asarray([
        (uv[0] / IMAGE_WIDTH) * 2.0 - 1.0,
        (uv[1] / IMAGE_HEIGHT) * 2.0 - 1.0,
    ])


class ObservationBuilder:
    """Map joints, moving tip, object, and target to the 38D policy observation."""

    def __init__(self, joint_ranges: np.ndarray, workspace: dict) -> None:
        self.joint_ranges = np.asarray(joint_ranges, dtype=np.float64)
        self.point_low = np.asarray([
            workspace["eef_x"][0], workspace["eef_y"][0]
        ], dtype=np.float64)
        self.point_high = np.asarray([
            workspace["eef_x"][1], workspace["eef_y"][1]
        ], dtype=np.float64)
        self.space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBSERVATION_SIZE,), dtype=np.float32
        )
        self.previous_tip_uv = np.zeros(2, dtype=np.float64)
        self.previous_object_uv = np.zeros(2, dtype=np.float64)
        self.initialized = False

    @staticmethod
    def _normalize(value: np.ndarray, low: np.ndarray,
                   high: np.ndarray) -> np.ndarray:
        return 2.0 * (value - low) / np.maximum(high - low, 1.0e-9) - 1.0

    def reset(self) -> None:
        self.previous_tip_uv[:] = 0.0
        self.previous_object_uv[:] = 0.0
        self.initialized = False

    def build(
        self,
        *,
        joint_qpos: np.ndarray,
        moving_tip_position: np.ndarray,
        previous_action: np.ndarray,
        moving_tip_uv: np.ndarray,
        object_uv: np.ndarray,
        target_uv: np.ndarray,
        object_bbox_min: np.ndarray,
        object_bbox_max: np.ndarray,
        object_visible: bool = True,
        target_visible: bool = True,
        detection_age: float = 0.0,
    ) -> np.ndarray:
        tip_uv = np.asarray(moving_tip_uv, dtype=np.float64)
        object_uv = np.asarray(object_uv, dtype=np.float64)
        target_uv = np.asarray(target_uv, dtype=np.float64)
        if self.initialized:
            tip_delta = tip_uv - self.previous_tip_uv
            object_delta = object_uv - self.previous_object_uv
        else:
            tip_delta = np.zeros(2, dtype=np.float64)
            object_delta = np.zeros(2, dtype=np.float64)
        self.previous_tip_uv = tip_uv.copy()
        self.previous_object_uv = object_uv.copy()
        self.initialized = True

        joints = np.asarray(joint_qpos, dtype=np.float64)
        joint_norm = self._normalize(
            joints, self.joint_ranges[:, 0], self.joint_ranges[:, 1]
        )
        target_vector = target_uv - object_uv
        target_distance = float(np.linalg.norm(target_vector))
        target_direction = target_vector / max(target_distance, 1.0e-9)
        lateral_direction = np.asarray([-target_direction[1], target_direction[0]])
        bbox_size = np.maximum(
            np.asarray(object_bbox_max) - np.asarray(object_bbox_min), 1.0
        )
        cube_scale = float(np.mean(bbox_size))
        pre_push_uv = object_uv - 1.5 * cube_scale * target_direction
        pre_push_local = normalize_pixel(pre_push_uv) - normalize_pixel(tip_uv)
        object_delta_local = np.asarray([
            np.dot(object_delta, target_direction) / cube_scale,
            np.dot(object_delta, lateral_direction) / cube_scale,
        ])
        if target_distance <= cube_scale:
            phase = np.asarray([0.0, 0.0, 1.0])
        elif np.linalg.norm(pre_push_uv - tip_uv) <= 0.45 * cube_scale:
            phase = np.asarray([0.0, 1.0, 0.0])
        else:
            phase = np.asarray([1.0, 0.0, 0.0])
        tip_base_norm = self._normalize(
            np.asarray(moving_tip_position[:2]), self.point_low, self.point_high
        )
        vector = np.concatenate((
            joint_norm,
            normalize_pixel(tip_uv),
            tip_delta / np.asarray([IMAGE_WIDTH, IMAGE_HEIGHT]),
            normalize_pixel(object_uv),
            object_delta / np.asarray([IMAGE_WIDTH, IMAGE_HEIGHT]),
            normalize_pixel(object_uv) - normalize_pixel(tip_uv),
            target_direction,
            np.asarray(previous_action),
            np.asarray([
                float(object_visible),
                float(target_visible),
                float(np.clip(detection_age, 0.0, 1.0)),
            ]),
            pre_push_local,
            object_delta_local,
            phase,
            normalize_pixel(target_uv),
            bbox_size / np.asarray([IMAGE_WIDTH, IMAGE_HEIGHT]),
            tip_base_norm,
            np.asarray([
                target_distance / PIXEL_DISTANCE_SCALE,
                np.linalg.norm(object_uv - tip_uv) / PIXEL_DISTANCE_SCALE,
            ]),
        ))
        if vector.shape != (OBSERVATION_SIZE,):
            raise RuntimeError(f"unexpected observation shape: {vector.shape}")
        if not np.all(np.isfinite(vector)):
            raise RuntimeError("observation contains NaN or infinity")
        return np.clip(vector, -1.0, 1.0).astype(np.float32)
