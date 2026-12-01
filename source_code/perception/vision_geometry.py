"""Perception geometry only; runtime surface height comes from calibration."""
import math
HALF = 0.0125

def wrap_square(angle_rad):
    if not math.isfinite(angle_rad):
        raise ValueError('yaw must be finite')
    return (angle_rad + math.pi / 4) % (math.pi / 2) - math.pi / 4
