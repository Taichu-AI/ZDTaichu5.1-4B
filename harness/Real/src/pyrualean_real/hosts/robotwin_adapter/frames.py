"""Offline geometry. Frame conventions are hypotheses until measured on this rig."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from pyrualean.robotwin import EEF_TO_TCP_M

# World axes: forward, left, up -> right, forward, up.
WORLD = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
# Virtual EEF +X points along Piper TCP +Z. Keep Y, so virtual Z = -X.
TOOL = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
STROKE = 0.08
# Archived poses, maps and the head mount encode the old base locations.
RECORDED_SEPARATION_M = 0.400
RIG_SEPARATION_M = 0.613
TABLE_Z_M = -0.30560621913151387  # Local table estimate from 2026-12-20 hand-eye fit.
VIRTUAL_TABLE_Z_M = 0.717
# Simulated J1 midpoint from reports/base-fit.json. Keep measured rig spacing.
REPLAY_ORIGIN = (.00465, -.419, VIRTUAL_TABLE_Z_M - TABLE_Z_M)


def vector(values, n):
    result = np.asarray(values, dtype=float)
    if result.shape != (n,) or not np.isfinite(result).all():
        raise ValueError(f"expected {n} finite values")
    return result


def tcp_rotation(values):
    matrix = np.asarray(values, dtype=float)
    if matrix.shape == (3,):
        pitch, yaw, roll = vector(values, 3)
        return Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=True).as_matrix()
    if (matrix.shape != (3, 3) or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(matrix), 1)):
        raise ValueError("invalid TCP rotation")
    return matrix


@dataclass(frozen=True)
class Frames:
    # Position of the physical base midpoint in virtual metres.
    origin: tuple[float, float, float] = (0., 0., 0.)

    # Only for historical recordings made with the original 400 mm assumption.
    separation_m: float = RECORDED_SEPARATION_M

    def base_shift(self, side):
        if not np.isfinite(self.separation_m) or self.separation_m <= 0:
            raise ValueError("invalid assumed base separation")
        sign = {"left": 1, "right": -1}[side]
        return np.array([0., sign * (self.separation_m - RECORDED_SEPARATION_M) / 2, 0.])

    def points(self, xyz):
        return np.asarray(xyz) @ WORLD.T + vector(self.origin, 3)

    def observe(self, raw):
        obs = {}
        for side in ("left", "right"):
            arm = raw[side]
            tcp = self.points(vector(arm["tcp_xyz_m"], 3) + self.base_shift(side))
            rotation = WORLD @ tcp_rotation(arm["tcp_rotation"]) @ TOOL
            quat = np.roll(Rotation.from_matrix(rotation).as_quat(), 1).tolist()
            eef = tcp - EEF_TO_TCP_M * rotation[:, 0]
            grip = float(arm["gripper_distance"])
            if not np.isfinite(grip) or not 0 <= grip <= 0.10:
                raise ValueError("invalid measured gripper opening")
            obs[f"{side}_gripper"] = float(np.clip(grip / STROKE, 0, 1))
            obs[f"{side}_eef_pose"] = eef.tolist() + quat
            obs[f"{side}_tcp_pose"] = tcp.tolist() + quat
        return obs

    def intent(self, name, args, state):
        side = args["arm"]
        if side not in ("left", "right"):
            raise ValueError("unknown arm")
        result = {"tool": name, "arm": side, "arguments": args}
        grip = args.get("val", 1.) if name == "release" else args.get("val", args.get("gripper"))
        if grip is not None:
            if not 0 <= grip <= 1:
                raise ValueError("invalid normalized opening")
            result["opening_m"] = STROKE * grip
        if name in ("move_to", "rotate_wrist"):
            pose = state[f"{side}_eef_pose"]
            eef = vector(args.get("xyz", pose[:3]), 3)
            quat = vector(pose[3:] if args.get("quat") is None else args["quat"], 4)
            rotation = Rotation.from_quat(np.roll(quat, -1))
            if name == "rotate_wrist":
                rotation = Rotation.from_euler("z", args["delta_yaw_deg"], degrees=True) * rotation
            r = rotation.as_matrix()
            tcp = eef + EEF_TO_TCP_M * r[:, 0]
            result["tcp_xyz_m"] = (WORLD.T @ (tcp - self.origin)).tolist()
            result["tcp_rotation"] = (WORLD.T @ r @ TOOL.T).tolist()
        return result
