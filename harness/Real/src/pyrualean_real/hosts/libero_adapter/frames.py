"""Native TCP to LIBERO EEF transforms, angles and gripper feedback."""
import math

import numpy as np

VIRTUAL_GRIPPER_STROKE_M = 0.08


def rigid(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1)):
        raise ValueError("expected a rigid 4x4 transform")
    return matrix




def angle(pose, axis):
    if axis == "yaw":
        return math.atan2(pose[1, 0], pose[0, 0])
    return math.atan2(pose[1, 2], -pose[2, 2])


def angles(pose):
    return {axis: angle(pose, axis) for axis in ("yaw", "pitch")}


def wrap(value):
    return math.atan2(math.sin(value), math.cos(value))


def opening(distance, *, stroke, feedback_margin=None):
    if feedback_margin is not None and (
            distance is None or not 0 <= distance <= stroke + feedback_margin):
        raise ValueError("invalid measured gripper distance")
    if distance is None or not math.isfinite(distance):
        raise ValueError("missing gripper feedback")
    return float(np.clip(distance / stroke, 0, 1)) * VIRTUAL_GRIPPER_STROKE_M


class Frames:
    def __init__(self, world_from_native=None, tcp_from_eef=None):
        self.world = rigid(np.eye(4) if world_from_native is None else world_from_native)
        self.tool = rigid(np.eye(4) if tcp_from_eef is None else tcp_from_eef)

    def observe(self, tcp):
        return self.world @ tcp @ self.tool

    def command(self, eef):
        return np.linalg.inv(self.world) @ eef @ np.linalg.inv(self.tool)

    def points(self, xyz):
        return xyz @ self.world[:3, :3].T + self.world[:3, 3]
