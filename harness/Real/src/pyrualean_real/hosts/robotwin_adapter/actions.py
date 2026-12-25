"""Waypoint sampling used by the live AgileX task planner."""
import numpy as np


def waypoint_indices(length, substeps):
    """RPent samples a planned qpos path, including its last point."""
    if length < 1 or substeps < 0:
        raise ValueError("invalid path length or substeps")
    if substeps == 1:
        return np.array([length-1])
    if substeps and substeps < length:
        return np.linspace(0, length-1, substeps).astype(int)
    return np.arange(length)
