"""Reference teacher v11gQ = v11gP with the placing point pulled toward the robot.
Diagnosis (trace_place.py, 12/19): the held cube hangs about 26-27 degrees tilted in the jaws while carried (grasp
11 mm above its bottom), touches the table on one edge, and on release falls flat 7-10 mm radially outward (mean
about 8.5 mm, every traced episode, successful or not). With the cube yaw 24-45 degrees from square its far corner
then ends 0.1-1.5 mm outside the 50 mm target, which was every v11gP hold failure.
v11gQ aims the held cube center PLACE_SHIFT short of the target along the target's radial direction, so that it
settles near the center. Everything else as v11gP."""
import numpy as np

import teacher_v11gP as base

PLACE_SHIFT = .0085   # m, mean outward settle measured on 12 traced v11gP placements


class ReferenceTeacher(base.ReferenceTeacher):
    def state(self):
        s = super().state()
        target = self.env.target_center_xy_m
        s["to_target"] = s["to_target"] - PLACE_SHIFT * target / np.linalg.norm(target)
        return s
