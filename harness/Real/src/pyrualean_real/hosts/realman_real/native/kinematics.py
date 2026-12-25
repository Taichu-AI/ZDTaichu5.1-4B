"""FK/IK engine and joint-space helpers for realMan.

The right arm is an RM65-B six-joint arm solved through ``rm65b_cascade`` with
the gripper TCP offset applied.  The shared world frame has its origin at the
right arm's SDK base and axes +x forward, +y left and +z up; the RM65-B SDK
base frame has x down, y forward and z right, so ``T_WORLD_FROM_ARM`` rotates
that base frame onto the shared world axes.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R_scipy

from pyrualean._backend import ToolError
from .constants import ARMS
from pyrualean_real.hosts.real_robot_common.tools import ArmLayout, interpolate_joints, rotation_from_rpy, rpy_from_rotation

ARM_JOINTS = {"right": slice(0, 6)}
ARM_LAYOUT = ArmLayout(arm_joints=ARM_JOINTS)

# Tool centre point of the right gripper (rm65b_cascade convention).
GRIPPER_CENTER_OFFSET_RIGHT = 0.2013
TCP_RIGHT_QUAT = [0.683014530818, -0.183005876110, 0.683014530818, 0.183005876110]

# Home configuration in radians for the six right-arm joints.
RIGHT_ARM_HOME = np.array([-2.799, 1.246, 2.094, -0.815, -1.621, 1.828])

# The shared world frame sits at the right arm's SDK base with axes +x forward
# (the direction the robot faces), +y left and +z up.  The RM65-B SDK base frame
# has x down, y forward and z right, so its axes in world coordinates are:
# base +x -> world -z, base +y -> world +x, base +z -> world -y.
T_WORLD_FROM_ARM = {
    "right": np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
}


def _cascade_lib_candidates() -> list[Path]:
    """Directories that may hold the ``rm65b_cascade`` python package."""
    candidates: list[Path] = []
    for env_name in ("REALMAN_CASCADE_LIB", "RM65B_CASCADE_LIB"):
        for entry in filter(None, os.environ.get(env_name, "").split(os.pathsep)):
            candidates.append(Path(entry).expanduser())
    return candidates


def _load_rm65b_cascade() -> Any:
    """Import the installed SDK or an explicitly configured SDK directory."""
    for candidate in _cascade_lib_candidates():
        text = str(candidate)
        if candidate.is_dir() and text not in sys.path:
            sys.path.insert(0, text)
    try:
        import rm65b_cascade
    except ImportError as exc:
        raise ImportError(
            "rm65b_cascade is not importable; set REALMAN_CASCADE_LIB (or "
            "RM65B_CASCADE_LIB) to the directory that holds the rm65b_cascade package"
        ) from exc
    return rm65b_cascade


class TCPFKIK:
    """rm65b_cascade FK/IK for the right arm, with the gripper TCP offset applied.

    solve() tries the strict solver (2mm/0.02rad), then a loose one (8mm/0.03rad),
    then retreats the target toward the measured pose. When the arm sits close to a
    joint limit the strict solver returns no solution at all, and the loose pass is
    both cheaper and closer to the requested pose than retreating.
    """

    def __init__(
        self,
        ik_max_time: float = 0.015,
        loose_position_err: float = 0.008,
        loose_rotation_err: float = 0.03,
    ) -> None:
        self._cascade = _load_rm65b_cascade()
        self.solver = self._make_solver(0.002, 0.02, ik_max_time)
        self.loose_solver = self._make_solver(
            loose_position_err, loose_rotation_err, ik_max_time
        )

    def _make_solver(
        self, position_err: float, rotation_err: float, ik_max_time: float
    ) -> Any:
        solver = self._cascade.CascadeIKSolver("rm65b")
        solver.init(
            position_err=float(position_err),
            rotation_err=float(rotation_err),
            max_seed_distance=0.5,
            min_opt_time=0.0,
            max_opt_time=float(ik_max_time),
            solve_type="Precision",
        )
        solver.set_tcp_offset(0.0, 0.0, GRIPPER_CENTER_OFFSET_RIGHT, *TCP_RIGHT_QUAT)
        return solver

    @staticmethod
    def rebuild_rotation(pose9d: Any) -> np.ndarray:
        col1 = np.asarray(pose9d[3:6], dtype=np.float64).copy()
        col1 /= np.linalg.norm(col1)
        col2 = np.asarray(pose9d[6:9], dtype=np.float64).copy()
        col2 -= np.dot(col1, col2) * col1
        col2 /= np.linalg.norm(col2)
        return np.column_stack([col1, col2, np.cross(col1, col2)])

    @staticmethod
    def mat4_to_pose9d(T: Any) -> np.ndarray:
        """4x4 TCP matrix -> xyz + the first two rotation columns (6D)."""
        pose = np.asarray(T, dtype=np.float64)
        return np.array(
            [
                pose[0, 3],
                pose[1, 3],
                pose[2, 3],
                pose[0, 0],
                pose[1, 0],
                pose[2, 0],
                pose[0, 1],
                pose[1, 1],
                pose[2, 1],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def pose9d_to_mat4(pose9d: Any) -> np.ndarray:
        """xyz + 6D rotation columns -> 4x4 homogeneous TCP matrix."""
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = TCPFKIK.rebuild_rotation(pose9d)
        T[:3, 3] = np.asarray(pose9d[:3], dtype=np.float64)
        return T

    def fk(self, joints: Any) -> np.ndarray:
        pose7d = np.asarray(
            self.solver.solve_fk_tcp(np.asarray(joints, dtype=np.float64).tolist()),
            dtype=np.float64,
        )
        rotation = R_scipy.from_quat(pose7d[3:7]).as_matrix()
        return np.array(
            [
                pose7d[0],
                pose7d[1],
                pose7d[2],
                rotation[0, 0],
                rotation[1, 0],
                rotation[2, 0],
                rotation[0, 1],
                rotation[1, 1],
                rotation[2, 1],
            ],
            dtype=np.float64,
        )

    def fk_mat4(self, joints: Any) -> np.ndarray:
        """q(6,) -> 4x4 TCP pose including the tool offset."""
        pose = np.asarray(
            self.solver.solve_fk_tcp_mat4(np.asarray(joints, dtype=np.float64).tolist()),
            dtype=np.float64,
        )
        if pose.shape != (4, 4):
            pose = self.pose9d_to_mat4(self.fk(joints))
        return pose

    @staticmethod
    def _to_pose7d(pose9d: Any) -> np.ndarray:
        rotation = TCPFKIK.rebuild_rotation(pose9d)
        quaternion = R_scipy.from_matrix(rotation).as_quat()
        return np.concatenate([np.asarray(pose9d[:3], dtype=np.float64), quaternion])

    def _ik(self, pose9d: Any, seed: Any, loose: bool = False) -> tuple[np.ndarray, bool]:
        solver = self.loose_solver if loose else self.solver
        try:
            ok, joints, _, _ = solver.solve_ik_tcp(
                np.asarray(seed, dtype=np.float64).tolist(),
                self._to_pose7d(pose9d).tolist(),
            )
            if ok:
                return np.asarray(joints, dtype=np.float64)[:6], True
        except Exception:  # noqa: BLE001
            pass
        return np.asarray(seed, dtype=np.float64)[:6].copy(), False

    def solve(
        self, pose9d: Any, seed: Any, measured_pose9d: Any = None
    ) -> tuple[np.ndarray | None, str]:
        """Return (joints6, kind) or (None, kind) when all attempts fail."""
        joints, ok = self._ik(pose9d, seed)
        if ok:
            return joints, "strict"

        joints, ok = self._ik(pose9d, seed, loose=True)
        if ok:
            return joints, "loose"

        if measured_pose9d is not None:
            for alpha in (0.5, 0.25, 0.1):
                target = self._retreat(pose9d, measured_pose9d, alpha)
                joints, ok = self._ik(target, seed)
                if ok:
                    return joints, f"retreat{alpha:g}"

        return None, "fail"

    @staticmethod
    def _retreat(pose9d: Any, measured_pose9d: Any, alpha: float) -> np.ndarray:
        """Move the target position and orientation toward the measured pose."""
        target = np.asarray(pose9d, dtype=np.float64).copy()
        measured = np.asarray(measured_pose9d, dtype=np.float64)
        target[:3] = measured[:3] + alpha * (target[:3] - measured[:3])

        q_target = R_scipy.from_matrix(TCPFKIK.rebuild_rotation(pose9d)).as_quat()
        q_measured = R_scipy.from_matrix(TCPFKIK.rebuild_rotation(measured)).as_quat()
        if np.dot(q_target, q_measured) < 0.0:
            q_target = -q_target
        q_mixed = q_measured + alpha * (q_target - q_measured)
        q_mixed /= np.linalg.norm(q_mixed)
        rotation = R_scipy.from_quat(q_mixed).as_matrix()
        target[3:6] = rotation[:, 0]
        target[6:9] = rotation[:, 1]
        return target


def _rot_err_deg(R_act: np.ndarray, R_tgt: np.ndarray) -> float:
    """Angle between two rotation matrices in degrees."""
    R = R_act.T @ R_tgt
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.rad2deg(np.arccos(cos)))


class TcpIkEngine:
    """Single-arm TCP IK engine on absolute SDK base-frame TCP targets.

    The target is expressed in the right arm's SDK base frame; the shared world
    frame maps onto it through ``T_WORLD_FROM_ARM``.  The underlying solver only
    carries a TCP tool offset and knows nothing about base placement, so no
    frame conversion happens in this class; world-frame callers go through
    ``RealManKinematics``.
    """

    def __init__(self, ik_max_time: float = 0.015) -> None:
        self.fkik_right = TCPFKIK(ik_max_time=ik_max_time)
        self.limits_right = (
            np.asarray(self.fkik_right.solver.get_lower_limits(), dtype=np.float64),
            np.asarray(self.fkik_right.solver.get_upper_limits(), dtype=np.float64),
        )
        self.home_q = RIGHT_ARM_HOME.copy()
        self.home_right = RIGHT_ARM_HOME.copy()

    @staticmethod
    def _violating_joints(
        q: np.ndarray, limits: tuple[np.ndarray, np.ndarray]
    ) -> np.ndarray:
        """Indices of joints outside their limits; empty means all within."""
        lower, upper = limits
        tol = 1e-6
        return np.where((q < lower - tol) | (q > upper + tol))[0]

    def solve_frame(
        self, T_r: np.ndarray, seed_q: np.ndarray
    ) -> tuple[np.ndarray, bool, np.ndarray]:
        """Solve one frame; return (q_sol(6,), ok_right, viol_right).

        ``T_r`` is a 4x4 TCP target in the right arm's SDK base frame and
        ``seed_q`` is a 6-joint seed in radians; NaN falls back to ``home_q``.
        If the arm fails to converge or ends up outside its joint limits, it
        falls back to ``seed_q`` untouched, so a failed frame is reported
        through ``ok_right`` rather than through a misplaced solution.
        """
        seed_q = np.asarray(seed_q, dtype=np.float64)
        if np.any(np.isnan(seed_q)):
            seed_q = self.home_q.copy()

        seed_r = seed_q[:6]
        measured = TCPFKIK.mat4_to_pose9d(self.fkik_right.fk_mat4(seed_r))
        target = TCPFKIK.mat4_to_pose9d(T_r)
        joints, _kind = self.fkik_right.solve(target, seed_r, measured_pose9d=measured)
        viol_r = np.array([], dtype=int)
        ok_r = False
        if joints is not None:
            q_r = np.asarray(joints, dtype=np.float64)
            viol_r = self._violating_joints(q_r, self.limits_right)
            ok_r = len(viol_r) == 0

        if not ok_r:
            return seed_q.copy(), False, viol_r
        return q_r, True, viol_r


class RealManKinematics:
    """Policy-facing kinematics: world-frame TCP poses over the right-arm solver."""

    def __init__(self, engine: Any = None) -> None:
        self._engine = TcpIkEngine() if engine is None else engine
        self._arm_from_world = {
            arm: np.linalg.inv(pose) for arm, pose in T_WORLD_FROM_ARM.items()
        }

    def _forward_sdk(self, arm: str, joints: Any) -> np.ndarray:
        """Return the 4x4 TCP pose in the arm's SDK reference frame."""
        if arm not in ARM_JOINTS:
            raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
        solver = self._engine.fkik_right
        pose = np.array(
            solver.fk_mat4(np.asarray(joints, dtype=float)[ARM_JOINTS[arm]]), dtype=float
        )
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"{arm} FK returned an invalid TCP pose")
        return pose

    def forward(self, arm: str, joints: Any) -> np.ndarray:
        """Return the 4x4 TCP pose in the shared world frame.

        The world frame is the right arm base with axes +x forward, +y left
        and +z up.
        """
        return T_WORLD_FROM_ARM[arm] @ self._forward_sdk(arm, joints)

    def solve_translation(
        self, arm: str, xyz: list[float], joints: Any, *, rotation: np.ndarray | None = None
    ) -> np.ndarray:
        """Hold or set orientation and return the solved full joint vector.

        ``xyz`` is a world-frame target and ``rotation``, when given, is the
        target 3x3 TCP orientation in the same world frame (None holds the
        measured one); the solver keeps working in the arm's own SDK frame, so
        the target is converted back before the IK call.
        """
        if arm not in ARM_JOINTS:
            raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
        seed = np.asarray(joints, dtype=float)
        pose = self._forward_sdk(arm, seed)
        point = self._arm_from_world[arm] @ np.array([*xyz, 1.0], dtype=float)
        pose[:3, 3] = point[:3]
        if rotation is not None:
            pose[:3, :3] = self._arm_from_world[arm][:3, :3] @ np.asarray(
                rotation, dtype=float
            )
        solved, ok, violations = self._engine.solve_frame(pose, seed.copy())
        if not ok or (violations is not None and len(violations)):
            raise ToolError("move_to", f"{arm} IK failed or reported a joint limit violation")
        result = np.asarray(solved, dtype=float)
        if result.shape != seed.shape or not np.isfinite(result[ARM_JOINTS[arm]]).all():
            raise ToolError("move_to", f"{arm} IK returned invalid joints")
        target = seed.copy()
        target[ARM_JOINTS[arm]] = result[ARM_JOINTS[arm]]
        return target


__all__ = [
    "ARM_JOINTS",
    "ARM_LAYOUT",
    "GRIPPER_CENTER_OFFSET_RIGHT",
    "RIGHT_ARM_HOME",
    "T_WORLD_FROM_ARM",
    "TCP_RIGHT_QUAT",
    "TCPFKIK",
    "RealManKinematics",
    "TcpIkEngine",
    "interpolate_joints",
    "rotation_from_rpy",
    "rpy_from_rotation",
]
