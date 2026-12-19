"""Reference teacher v11gR = v11gQ (placing point 8.5 mm short) with 10 mm more height margin (12/19).
Real robot (C, 12/19): the jaws ran low and pushed the cube while approaching; the arm sags and lags, and the gripper
went 8-10 mm past the grasp point while descending. In simulation under the fitted servo condition the held cube also
touched the table before the target while carried (traces of v11gP / v11gQ, placed 16-19 mm short).
  HOVER_H      .048 -> .058  TCP above the cube bottom while aligning. The sideways-move threshold (HOVER_H - 16 mm)
                             rises with it: from the ready pose the jaw tips (about 10 mm below the TCP) now clear the
                             cube top (25 mm) by about 7 mm before the TCP moves sideways, instead of being 3 mm below it.
  CARRY_CLEAR  .022 -> .032  cube bottom above the table while carrying.
The constants are read from the teacher_v11gC module by its act(), so they are set there; evaluate one teacher per
process."""
import teacher_v11gC as C
import teacher_v11gQ as base

C.HOVER_H = .058
C.CARRY_CLEAR = .032
ReferenceTeacher = base.ReferenceTeacher
