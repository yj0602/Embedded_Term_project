"""Bridge a Member B `/pickplace/cube` JSON record to the SAC detector contract.

This is deliberately ROS-independent.  A ROS subscriber can call ``ingest``
from its callback, while Team A's ``PolicyObservation`` pulls one fresh
``CubeDetection`` through ``detect()``.  Invalid, duplicate, old, or malformed
records never synthesize a cube pose.
"""
import json
import math

import numpy as np


def _cube_detection_type():
    # Keep ROS-free perception tests independent of MuJoCo/Gym imports.
    from pick_place_sac.observation import CubeDetection
    return CubeDetection


def record_to_cube_detection(record, captured_at_s, cube_detection_type=None):
    """Validate one B record and make the current 33D-policy detector value.

    ``captured_at_s`` must already use the policy episode clock.  The policy
    consumes only plane XY and yaw; Z and confidence remain in the ROS record
    for C/debugging and are intentionally not inserted into the observation.
    """
    if not isinstance(record, dict) or record.get('valid') is not True:
        return None
    if record.get('frame_id') != 'base_link':
        return None
    center = record.get('center_xyz_m')
    try:
        xy = np.asarray(center[:2], dtype=float)
        yaw = float(record['yaw_rad'])
        confidence = float(record['confidence'])
        captured_at_s = float(captured_at_s)
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    if (np.shape(center) != (3,) or np.shape(xy) != (2,)
            or not np.isfinite([*xy, yaw, confidence, captured_at_s]).all()
            or not 0 <= confidence <= 1 or captured_at_s < 0):
        return None
    factory = _cube_detection_type() if cube_detection_type is None else cube_detection_type
    return factory(xy, yaw, captured_at_s)


class JsonCubeDetector:
    """One-shot detector adapter preserving the original capture timestamp.

    ``episode_origin_stamp_s`` is the ROS image-clock timestamp at the policy
    episode start.  Calling ``detect`` repeatedly without a newer image returns
    ``None``; consequently ``PolicyObservation`` ages its previous observation
    instead of treating the same image as new data.
    """
    def __init__(self, episode_origin_stamp_s, cube_detection_type=None):
        origin = float(episode_origin_stamp_s)
        if not math.isfinite(origin) or origin < 0:
            raise ValueError('episode origin must be a nonnegative finite stamp')
        self.episode_origin_stamp_s = origin
        self.cube_detection_type = cube_detection_type
        self._last_stamp_s = None
        self._pending = None
        self.last_record = None

    def ingest(self, payload):
        """Accept a JSON string or mapping. Returns True only for a new pose."""
        try:
            record = json.loads(payload) if isinstance(payload, str) else payload
            stamp = float(record['stamp_s'])
        except (TypeError, ValueError, KeyError, json.JSONDecodeError):
            return False
        if not math.isfinite(stamp) or stamp < self.episode_origin_stamp_s:
            return False
        # Equal stamps are repeated camera frames, not a fresh detection.
        if self._last_stamp_s is not None and stamp <= self._last_stamp_s:
            return False
        detection = record_to_cube_detection(record, stamp - self.episode_origin_stamp_s,
                                             self.cube_detection_type)
        self._last_stamp_s = stamp
        self.last_record = record
        self._pending = detection
        return detection is not None

    def detect(self):
        detection, self._pending = self._pending, None
        return detection
