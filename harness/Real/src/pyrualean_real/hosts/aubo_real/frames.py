"""Aubo tool calibration and gripper parameters for the shared LIBERO adapter."""
from functools import partial

import numpy as np

from ..libero_adapter.frames import Frames as AdapterFrames
from ..libero_adapter.frames import angles as angles, rigid as rigid, wrap as wrap
from ..libero_adapter.frames import opening as gripper_opening
from ..libero_adapter.motion import BOUNDED, feedback, plan as plan_motion

STROKE = 0.098
DEFAULT_TOOL = [[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1]]


class Frames(AdapterFrames):
    def __init__(self, world_from_base=np.eye(4), tcp_from_eef=DEFAULT_TOOL):
        super().__init__(world_from_base, tcp_from_eef)


opening = partial(gripper_opening, stroke=STROKE)
plan = partial(plan_motion, stroke=STROKE, policy=BOUNDED)


def result(name, args, start, end, targets, used, before, after):
    return feedback(name, args, start, end, targets, used, [before, after])
