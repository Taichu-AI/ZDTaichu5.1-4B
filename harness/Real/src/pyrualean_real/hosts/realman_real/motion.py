"""RealMan gripper parameters and checked LIBERO motion semantics."""
from functools import partial

from ..libero_adapter.frames import angle as angle, rigid as rigid, wrap as wrap
from ..libero_adapter.motion import CHECKED, feedback as feedback, plan as plan_motion
from .native.constants import GRIPPER_STROKE_M

plan = partial(plan_motion, stroke=GRIPPER_STROKE_M, policy=CHECKED)
