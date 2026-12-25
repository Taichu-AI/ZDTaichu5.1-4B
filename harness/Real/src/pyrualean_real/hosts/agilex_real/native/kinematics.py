"""FK/IK engine and joint-space helpers for the Agilex Aloha dual Piper arms.

The module is self-contained: the Piper kinematic chain and the numerical
inverse kinematics are implemented here directly so nothing under
``hosts/agilex_aloha`` has to be imported.  Each arm has six revolute joints;
the seventh value of its ROS ``JointState`` is the parallel gripper opening
in metres and is handled separately from the arm kinematics.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pyrualean._backend import ToolError
from .constants import ARMS
from pyrualean_real.hosts.real_robot_common.tools import ArmLayout, interpolate_joints, rotation_from_rpy, rpy_from_rotation

ARM_JOINTS = {"left": slice(0, 6), "right": slice(6, 12)}
ARM_LAYOUT = ArmLayout(arm_joints=ARM_JOINTS)

# Joint chain extracted from piper_description.urdf (link6 is the flange frame).
# Each entry is (origin xyz, origin rpy) followed by a rotation about local +Z.
_PIPER_CHAIN = (
    ((0.0, 0.0, 0.123), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (1.5708, -0.1359, -3.1416)),
    ((0.28503, 0.0, 0.0), (0.0, 0.0, -1.7939)),
    ((-0.021984, -0.25075, 0.0), (1.5708, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (-1.5708, 0.0, 0.0)),
    ((8.8259e-05, -0.091, 0.0), (1.5708, 0.0, 0.0)),
)

# The real gripper TCP (finger contact point) lies 0.14 m beyond URDF link6 along
# link6 +z, so every reported or commanded TCP pose includes this tool offset.
TCP_OFFSET_M = 0.14
_TCP_FROM_LINK6 = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, TCP_OFFSET_M],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

PIPER_JOINT_LIMITS = np.array(
    [
        [-2.618, 2.168],
        [0.0, 3.140],
        [-2.967, 0.0],
        [-1.745, 1.745],
        [-1.220, 1.220],
        [-2.0944, 2.0944],
    ],
    dtype=np.float64,
)

# Start configuration of the two arms in radians (six joints each), matching
# the hardware's recorded ``joint_state0``.
LEFT_ARM_HOME = np.array([-0.428, 0.269, -0.682, -0.153, 0.876, 0.156], dtype=np.float64)
RIGHT_ARM_HOME = np.array([0.402, 0.333, -0.501, 0.015, 0.878, -0.054], dtype=np.float64)

# The shared world frame sits midway between the two Piper bases and keeps
# the Piper base orientation (x forward, y left, z up).  The bases stand side
# by side 0.4 m apart along y, so the left base is shifted +0.2 m and the
# right base -0.2 m; both arms report and accept TCP poses in this frame.
BASE_SEPARATION_M = 0.4
T_WORLD_FROM_ARM = {
    "left": np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, BASE_SEPARATION_M / 2.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    ),
    "right": np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, -BASE_SEPARATION_M / 2.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    ),
}


def position_err(x, y, z, target_x, target_y, target_z):
    """Euclidean distance between two TCP positions."""
    dx = x - target_x
    dy = y - target_y
    dz = z - target_z
    return float(np.sqrt(dx * dx + dy * dy + dz * dz))


def _rot_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rpy_matrix(roll, pitch, yaw):
    # URDF fixed-axis roll-pitch-yaw: Rz(yaw) * Ry(pitch) * Rx(roll)
    return _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)


def _origin_transform(xyz, rpy):
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = _rpy_matrix(*rpy)
    transform[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return transform


def _joint_transform(theta):
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = _rot_z(theta)
    return transform


def _chain_frames(joint_positions):
    """Return the 4x4 transform of every link frame along the chain."""
    joints = np.asarray(joint_positions, dtype=np.float64).reshape(-1)
    if joints.shape[0] != len(_PIPER_CHAIN):
        raise ValueError(f"Expected {len(_PIPER_CHAIN)} joint values, got {joints.shape[0]}")

    transform = np.eye(4, dtype=np.float64)
    frames = []
    for q, (xyz, rpy) in zip(joints, _PIPER_CHAIN):
        transform = transform @ _origin_transform(xyz, rpy) @ _joint_transform(q)
        frames.append(transform.copy())
    return frames


def euler_to_quaternion(roll, pitch, yaw):
    """Convert roll/pitch/yaw (rad) to quaternion [x, y, z, w].

    Matches tf.transformations.quaternion_from_euler(roll, pitch, yaw).
    """
    hr = roll * 0.5
    hp = pitch * 0.5
    hy = yaw * 0.5

    cr, sr = np.cos(hr), np.sin(hr)
    cp, sp = np.cos(hp), np.sin(hp)
    cy, sy = np.cos(hy), np.sin(hy)

    return np.array(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ],
        dtype=np.float64,
    )


def quaternion_to_euler(quaternion):
    """Convert quaternion [x, y, z, w] to roll/pitch/yaw (rad)."""
    x, y, z, w = np.asarray(quaternion, dtype=np.float64).reshape(-1)
    roll = float(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    pitch = float(np.arcsin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))))
    yaw = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    return roll, pitch, yaw


def _matrix_to_quaternion(rotation):
    trace = float(np.trace(rotation))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (rotation[2, 1] - rotation[1, 2]) / s
        y = (rotation[0, 2] - rotation[2, 0]) / s
        z = (rotation[1, 0] - rotation[0, 1]) / s
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        s = np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2.0
        w = (rotation[2, 1] - rotation[1, 2]) / s
        x = 0.25 * s
        y = (rotation[0, 1] + rotation[1, 0]) / s
        z = (rotation[0, 2] + rotation[2, 0]) / s
    elif rotation[1, 1] > rotation[2, 2]:
        s = np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2.0
        w = (rotation[0, 2] - rotation[2, 0]) / s
        x = (rotation[0, 1] + rotation[1, 0]) / s
        y = 0.25 * s
        z = (rotation[1, 2] + rotation[2, 1]) / s
    else:
        s = np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2.0
        w = (rotation[1, 0] - rotation[0, 1]) / s
        x = (rotation[0, 2] + rotation[2, 0]) / s
        y = (rotation[1, 2] + rotation[2, 1]) / s
        z = 0.25 * s
    return np.array([x, y, z, w], dtype=np.float64)


def _tcp_frame(link6: np.ndarray) -> np.ndarray:
    """Apply the tool offset that moves the link6 flange frame to the gripper TCP."""
    return link6 @ _TCP_FROM_LINK6


def tcp_fk(joint_positions):
    """Forward kinematics: 6 joint angles (rad) -> TCP pose 4x4 transform."""
    return _tcp_frame(_chain_frames(joint_positions)[-1])


def tcp_fk_pose(joint_positions):
    """Forward kinematics returning (position[3], quaternion[4] as x,y,z,w)."""
    transform = tcp_fk(joint_positions)
    position = transform[:3, 3]
    rotation = transform[:3, :3]
    quaternion = _matrix_to_quaternion(rotation)
    return position, quaternion


def _rotation_log(rotation):
    """Axis-angle vector (rad) of a rotation matrix."""
    trace = float(np.trace(rotation))
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
    theta = float(np.arccos(cos_theta))
    if theta < 1e-8:
        return 0.5 * np.array(
            [
                rotation[2, 1] - rotation[1, 2],
                rotation[0, 2] - rotation[2, 0],
                rotation[1, 0] - rotation[0, 1],
            ],
            dtype=np.float64,
        )
    if np.pi - theta < 1e-5:
        # Near pi: extract axis from the symmetric part.
        diagonal = np.maximum((np.diag(rotation) + 1.0) * 0.5, 0.0)
        axis = np.sqrt(diagonal)
        index = int(np.argmax(axis))
        if axis[index] > 1e-8:
            for i in range(3):
                if i != index:
                    axis[i] = rotation[index, i] / (2.0 * axis[index])
        norm = np.linalg.norm(axis)
        if norm < 1e-8:
            axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            axis = axis / norm
        return axis * theta
    scale = theta / (2.0 * np.sin(theta))
    return scale * np.array(
        [
            rotation[2, 1] - rotation[1, 2],
            rotation[0, 2] - rotation[2, 0],
            rotation[1, 0] - rotation[0, 1],
        ],
        dtype=np.float64,
    )


def _geometric_jacobian(joint_positions):
    frames = _chain_frames(joint_positions)
    end_position = _tcp_frame(frames[-1])[:3, 3]
    jacobian = np.zeros((6, len(_PIPER_CHAIN)), dtype=np.float64)
    for i, frame in enumerate(frames):
        axis = frame[:3, 2]
        origin = frame[:3, 3]
        jacobian[:3, i] = np.cross(axis, end_position - origin)
        jacobian[3:, i] = axis
    return jacobian


def tcp_ik(
    target_transform,
    initial_joints=None,
    max_iters=200,
    position_tolerance=1e-4,
    orientation_tolerance=1e-3,
    damping=1e-3,
    max_step=0.35,
):
    """Numerical inverse kinematics: TCP pose 4x4 -> 6 joint angles (rad).

    Returns None when the solver fails to converge within `max_iters`.
    """
    target = np.asarray(target_transform, dtype=np.float64)
    if target.shape != (4, 4):
        raise ValueError(f"target_transform must be 4x4, got {target.shape}")

    if initial_joints is None:
        joints = np.zeros(len(_PIPER_CHAIN), dtype=np.float64)
    else:
        joints = np.asarray(initial_joints, dtype=np.float64).reshape(-1).copy()
        if joints.shape[0] != len(_PIPER_CHAIN):
            raise ValueError(f"Expected {len(_PIPER_CHAIN)} joint values, got {joints.shape[0]}")

    lower = PIPER_JOINT_LIMITS[:, 0]
    upper = PIPER_JOINT_LIMITS[:, 1]

    for _ in range(max_iters):
        frames = _chain_frames(joints)
        current = _tcp_frame(frames[-1])
        position_error = target[:3, 3] - current[:3, 3]
        rotation_error = _rotation_log(target[:3, :3] @ current[:3, :3].T)

        if (
            np.linalg.norm(position_error) < position_tolerance
            and np.linalg.norm(rotation_error) < orientation_tolerance
        ):
            return np.clip(joints, lower, upper)

        error = np.concatenate([position_error, rotation_error])
        jacobian = _geometric_jacobian(joints)
        jacobian_t = jacobian.T
        matrix = jacobian @ jacobian_t + (damping**2) * np.eye(6)
        delta = jacobian_t @ np.linalg.solve(matrix, error)
        max_delta = np.max(np.abs(delta))
        if max_delta > max_step:
            delta *= max_step / max_delta
        joints = np.clip(joints + delta, lower, upper)

    final = _tcp_frame(_chain_frames(joints)[-1])
    final_position_error = np.linalg.norm(target[:3, 3] - final[:3, 3])
    final_rotation_error = np.linalg.norm(_rotation_log(target[:3, :3] @ final[:3, :3].T))
    if (
        final_position_error < position_tolerance * 10
        and final_rotation_error < orientation_tolerance * 10
    ):
        return np.clip(joints, lower, upper)
    return None


def tcp_ik_xyz_rpy(x, y, z, roll, pitch, yaw, initial_joints=None, **kwargs):
    """Convenience IK wrapper taking a TCP position + roll/pitch/yaw."""
    target = np.eye(4, dtype=np.float64)
    target[:3, :3] = _rpy_matrix(roll, pitch, yaw)
    target[:3, 3] = np.array([x, y, z], dtype=np.float64)
    return tcp_ik(target, initial_joints=initial_joints, **kwargs)


def _validate_arm(arm: str) -> None:
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")


def _rotation_error_deg(actual: np.ndarray, goal: np.ndarray) -> float:
    relative = actual[:3, :3].T @ goal[:3, :3]
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.rad2deg(np.arccos(cosine)))


def _arm_joints(arm: str, joints: Any) -> np.ndarray:
    """Extract the six joints of ``arm`` from a full vector or a bare six-joint seed."""
    values = np.asarray(joints, dtype=np.float64).reshape(-1)
    if values.shape[0] == len(_PIPER_CHAIN):
        return values
    if values.shape[0] < ARM_LAYOUT.n_arm_joints:
        raise ValueError(
            f"expected {ARM_LAYOUT.n_arm_joints} arm joints (left 6, right 6), "
            f"got {values.shape[0]}"
        )
    return values[ARM_JOINTS[arm]]


class AgilexAlohaKinematics:
    """Policy-facing kinematics: world-frame TCP poses for both Piper arms."""

    def __init__(self) -> None:
        self._arm_from_world = {
            arm: np.linalg.inv(pose) for arm, pose in T_WORLD_FROM_ARM.items()
        }

    def forward(self, arm: str, joints: Any) -> np.ndarray:
        """Return the 4x4 TCP pose of ``arm`` in the shared world frame."""
        _validate_arm(arm)
        q = _arm_joints(arm, joints)
        pose = T_WORLD_FROM_ARM[arm] @ tcp_fk(q)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"{arm} FK returned an invalid TCP pose")
        return pose

    def solve_translation(
        self,
        arm: str,
        xyz: list[float] | tuple[float, ...] | np.ndarray,
        joints: Any,
        *,
        rotation: np.ndarray | None = None,
    ) -> np.ndarray:
        """Hold or set orientation and return the joints for a world-frame target.

        ``xyz`` is a world-frame target and ``rotation``, when given, is the
        target 3x3 TCP orientation in the same world frame (None holds the
        measured one).  The target is converted into the arm's own Piper base
        frame before the numerical IK runs; the other arm's joints (if any)
        are copied from the seed untouched.  Raises ``ToolError`` when the
        target is out of reach or outside the Piper joint limits.
        """
        _validate_arm(arm)
        seed = np.asarray(joints, dtype=np.float64).reshape(-1)
        q_seed = _arm_joints(arm, seed)
        target_xyz = np.asarray(xyz, dtype=np.float64).reshape(-1)
        if target_xyz.shape != (3,) or not np.isfinite(target_xyz).all():
            raise ValueError("xyz must contain three finite metres")

        current = tcp_fk(q_seed)
        target = current.copy()
        arm_from_world = self._arm_from_world[arm]
        point = arm_from_world @ np.array([*target_xyz, 1.0], dtype=np.float64)
        target[:3, 3] = point[:3]
        if rotation is not None:
            target[:3, :3] = arm_from_world[:3, :3] @ np.asarray(rotation, dtype=np.float64)

        solution = tcp_ik(target, initial_joints=q_seed)
        if solution is None:
            raise ToolError("move_to", f"{arm} IK failed to converge")
        solved = np.asarray(solution, dtype=np.float64)
        lower = PIPER_JOINT_LIMITS[:, 0]
        upper = PIPER_JOINT_LIMITS[:, 1]
        if np.any(solved < lower - 1e-6) or np.any(solved > upper + 1e-6):
            raise ToolError("move_to", f"{arm} IK reported a joint limit violation")
        achieved = tcp_fk(solved)
        if (
            float(np.linalg.norm(achieved[:3, 3] - target[:3, 3])) > 2e-3
            or _rotation_error_deg(achieved, target) > 1.0
        ):
            raise ToolError("move_to", f"{arm} IK solution failed the FK pose check")

        if seed.shape[0] == len(_PIPER_CHAIN):
            return solved
        result = seed.copy()
        result[ARM_JOINTS[arm]] = solved
        return result


__all__ = [
    "ARM_JOINTS",
    "ARM_LAYOUT",
    "AgilexAlohaKinematics",
    "BASE_SEPARATION_M",
    "LEFT_ARM_HOME",
    "PIPER_JOINT_LIMITS",
    "RIGHT_ARM_HOME",
    "TCP_OFFSET_M",
    "T_WORLD_FROM_ARM",
    "euler_to_quaternion",
    "interpolate_joints",
    "position_err",
    "quaternion_to_euler",
    "rotation_from_rpy",
    "rpy_from_rotation",
    "tcp_fk",
    "tcp_fk_pose",
    "tcp_ik",
    "tcp_ik_xyz_rpy",
]
