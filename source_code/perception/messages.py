"""ROS-independent draft adapter for INTERFACE.md; no shared schema changes."""
import math
from .vision_geometry import wrap_square


def make_record(stamp_s, detection=None):
    """Invalid poses use null, never a plausible zero position or a cached pose."""
    stamp_s = float(stamp_s)
    if not math.isfinite(stamp_s) or stamp_s < 0:
        raise ValueError('stamp_s must be finite and nonnegative')
    record = dict(stamp_s=stamp_s, frame_id='base_link', center_xyz_m=None,
                  yaw_rad=None, valid=False, confidence=0.0)
    if detection is None:
        return record
    xyz = [float(x) for x in detection.xyz]
    yaw, confidence = float(detection.yaw), float(detection.confidence)
    if len(xyz) != 3 or not all(math.isfinite(x) for x in [*xyz, yaw, confidence]):
        raise ValueError('nonfinite or malformed detection')
    if not 0 <= confidence <= 1:
        raise ValueError('confidence outside [0, 1]')
    record.update(center_xyz_m=xyz, yaw_rad=wrap_square(yaw),
                  valid=True, confidence=confidence)
    return record


class Freshness:
    """ROS time checks plus monotonic reception watchdog; reset after clock rewind."""
    def __init__(self, max_age_s=0.5, future_tolerance_s=0.05):
        if not math.isfinite(max_age_s) or max_age_s <= 0:
            raise ValueError('max_age_s must be positive')
        if not math.isfinite(future_tolerance_s) or future_tolerance_s < 0:
            raise ValueError('future_tolerance_s must be nonnegative')
        self.max_age_s = max_age_s
        self.future_tolerance_s = future_tolerance_s
        self.last_stamp = None
        self.last_arrival = None
        self.last_now = None

    def check(self, stamp, now, arrival):
        if not all(math.isfinite(v) for v in (stamp, now, arrival)) or min(stamp, now) < 0:
            return 'invalid_time'
        if self.last_now is not None and now < self.last_now:
            self.last_stamp = self.last_arrival = None
        self.last_now = now
        if stamp > now + self.future_tolerance_s:
            return 'future_image'
        if now - stamp > self.max_age_s:
            return 'stale_image'
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return 'out_of_order_image'
        self.last_stamp, self.last_arrival = stamp, arrival
        return None

    def expired(self, arrival):
        return self.last_arrival is None or arrival - self.last_arrival > self.max_age_s
