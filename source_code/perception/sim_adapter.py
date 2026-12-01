"""MuJoCo rendered-image adapter with the same record contract as ROS.

This module intentionally never reads a cube body/geom state.  The published
record is produced only from a rendered camera frame; simulator state may be
used separately by an evaluation script as ground truth.
"""
import cv2

from .messages import make_record


class RenderedFrameAdapter:
    """Convert MuJoCo RGB render output to the BGR detector input and JSON record."""
    def __init__(self, detector, camera_name='top_view'):
        self.detector = detector
        self.camera_name = camera_name

    def observe(self, render_camera, stamp_s):
        """Call ``render_camera(camera_name)`` once and return ``(record, bgr)``."""
        rgb = render_camera(self.camera_name)
        if rgb is None:
            return make_record(stamp_s), None
        if rgb.dtype.name != 'uint8' or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError('MuJoCo camera must return uint8 RGB image')
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return make_record(stamp_s, self.detector.detect(bgr)), bgr

