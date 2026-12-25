"""FK/IK engine and joint-space helpers for aubo.

The right arm is an AUBO C5 six-joint arm solved with Pinocchio against the
calibrated URDF, with the gripper TCP offset applied in code.  The shared world
frame is the arm's own base frame, whose axes are +x forward, +y left and +z up,
so no inter-arm base transform is involved.
"""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from pyrualean._backend import ToolError
from .constants import ARMS
from pyrualean_real.hosts.real_robot_common.tools import ArmLayout, interpolate_joints, rotation_from_rpy, rpy_from_rotation

ARM_JOINTS = {"right": slice(0, 6)}
ARM_LAYOUT = ArmLayout(arm_joints=ARM_JOINTS)

# TCP tool offset relative to the wrist3_Link flange (measured on hardware, metres / xyzw).
TCP_OFFSET_POS = (0.0, 0.0, 0.205)
TCP_OFFSET_QUAT = (
    -0.18301270189221938,
    -0.6830127018922194,
    -0.18301270189221916,
    0.6830127018922192,
)

#: URDF expected by the real C5 controller (aubo_C5 subtype 10).
DEFAULT_URDF_NAME = "aubo_C5_39_calibrated_pika_gripper.urdf"

# Home configuration in radians for the six right-arm joints (degrees in the source script).
_AUBO_HOME_DEG = (-0.61, 45.26, 131.53, 45.34, 92.45, -62.37)
AUBO_HOME = np.array([np.deg2rad(value) for value in _AUBO_HOME_DEG], dtype=np.float64)
RIGHT_ARM_HOME = AUBO_HOME

# The shared world frame is the right arm's own AUBO base frame, whose axes are
# +x forward, +y left and +z up.
T_WORLD_FROM_ARM = {"right": np.eye(4)}


def _urdf_candidates() -> list[Path]:
    """Paths that may hold the calibrated AUBO URDF."""
    candidates: list[Path] = []
    explicit = os.environ.get("AUBO_URDF_PATH")
    if explicit:
        candidates.append(Path(explicit).expanduser())
    description = os.environ.get("AUBO_DESCRIPTION_DIR")
    if description:
        base = Path(description).expanduser()
        candidates.extend(
            [
                base / "urdf" / DEFAULT_URDF_NAME,
                base / DEFAULT_URDF_NAME,
            ]
        )
    return candidates


def _resolve_urdf(
    urdf_path: str | os.PathLike[str] | None = None,
) -> tuple[Path, Path]:
    """Return ``(urdf_path, package_dir)`` for the calibrated AUBO URDF."""
    path: Path | None = None
    if urdf_path is not None:
        candidate = Path(urdf_path).expanduser()
        if candidate.is_dir():
            options = [
                candidate / "urdf" / DEFAULT_URDF_NAME,
                candidate / "aubo_description" / "urdf" / DEFAULT_URDF_NAME,
                candidate / DEFAULT_URDF_NAME,
            ]
            path = next((option for option in options if option.is_file()), None)
            if path is None:
                raise FileNotFoundError(
                    f"no {DEFAULT_URDF_NAME} found under {candidate}; "
                    "pass the URDF file path or set AUBO_URDF_PATH"
                )
        elif candidate.is_file():
            path = candidate
        else:
            raise FileNotFoundError(
                f"aubo URDF not found at {candidate}; "
                "pass a valid path or set AUBO_URDF_PATH"
            )
    else:
        for candidate in _urdf_candidates():
            if candidate.is_file():
                path = candidate
                break
        if path is None:
            raise FileNotFoundError(
                f"aubo URDF {DEFAULT_URDF_NAME} not found; set AUBO_URDF_PATH to "
                "the calibrated URDF or AUBO_DESCRIPTION_DIR to the aubo_description package"
            )
    path = path.resolve()
    parents = path.parents
    # Package lookup (package://aubo_description/...) needs the directory that
    # contains the aubo_description package.
    if len(parents) >= 2 and parents[1].name == "aubo_description":
        package_dir = parents[2] if len(parents) >= 3 else parents[1]
    elif parents and parents[0].name == "aubo_description":
        package_dir = parents[1] if len(parents) >= 2 else parents[0]
    else:
        package_dir = path.parent
    return path, package_dir


def _package_root_from_meshes(meshes_dir: str | os.PathLike[str]) -> Path:
    """Return the directory that replaces ``package://aubo_description/``."""
    path = Path(meshes_dir).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"aubo meshes directory not found: {path}")
    if path.name != "meshes":
        raise ValueError(f"meshes must point to a meshes directory, got {path}")
    return path.parent


def _build_models(pin: Any, urdf_path: Path, package_dir: Path, meshes_dir: Any) -> tuple:
    if meshes_dir is None:
        return pin.buildModelsFromUrdf(
            filename=str(urdf_path), package_dirs=[str(package_dir)]
        )

    package_root = _package_root_from_meshes(meshes_dir)
    with TemporaryDirectory(prefix="aubo-urdf-") as tmp_dir:
        staged_urdf = Path(tmp_dir) / urdf_path.name
        urdf = urdf_path.read_text(encoding="utf-8")
        urdf = urdf.replace(
            "package://aubo_description/", f"{package_root.as_posix()}/"
        )
        staged_urdf.write_text(urdf, encoding="utf-8")
        return pin.buildModelsFromUrdf(filename=str(staged_urdf))


def _load_pinocchio() -> Any:
    """Import Pinocchio lazily so importing the module needs no robot stack."""
    try:
        import pinocchio as pin
    except ImportError as exc:
        raise ImportError(
            "Pinocchio is required for aubo kinematics; install pinocchio "
            "(python3 -m pip install pin)"
        ) from exc
    return pin


class TCPFK:
    """Pinocchio TCP forward kinematics: 6 joints -> flange plus TCP offset."""

    # Kept as class attributes for source compatibility.
    TCP_OFFSET_POS = list(TCP_OFFSET_POS)
    TCP_OFFSET_QUAT = list(TCP_OFFSET_QUAT)

    def __init__(
        self,
        urdf_path: str | os.PathLike[str] | None = None,
        package_dir: str | os.PathLike[str] | None = None,
        meshes_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        pin = _load_pinocchio()
        from scipy.spatial.transform import Rotation as R_scipy

        resolved_urdf, resolved_package = _resolve_urdf(urdf_path)
        if package_dir is not None:
            resolved_package = Path(package_dir).expanduser().resolve()
        if meshes_dir is not None:
            resolved_package = _package_root_from_meshes(meshes_dir)
        self._pin = pin
        self.urdf_path = resolved_urdf
        self.package_dir = resolved_package
        self.model, _, _ = _build_models(
            pin, resolved_urdf, resolved_package, meshes_dir
        )
        self.data = self.model.createData()
        self.w3_frame_name = "wrist3_Link"
        w3_id = self.model.getFrameId(self.w3_frame_name)
        if w3_id >= self.model.nframes:
            raise ValueError(f"Frame '{self.w3_frame_name}' not found in URDF")
        self.w3_id = w3_id
        tcp_rot = R_scipy.from_quat(self.TCP_OFFSET_QUAT).as_matrix()
        self.T_flange_to_tcp = pin.SE3(
            tcp_rot, np.asarray(self.TCP_OFFSET_POS, dtype=np.float64)
        )
        self.neutral = pin.neutral(self.model)
        self.lower = np.asarray(self.model.lowerPositionLimit[:6], dtype=np.float64)
        self.upper = np.asarray(self.model.upperPositionLimit[:6], dtype=np.float64)

    def get_lower_limits(self) -> np.ndarray:
        return self.lower.copy()

    def get_upper_limits(self) -> np.ndarray:
        return self.upper.copy()

    @staticmethod
    def _se3_to_9d(se3: Any) -> np.ndarray:
        """SE3 -> 9D pose [x, y, z, col1(3), col2(3)]."""
        pos = np.asarray(se3.translation, dtype=np.float64)
        rotation = np.asarray(se3.rotation, dtype=np.float64)
        return np.array(
            [
                pos[0],
                pos[1],
                pos[2],
                rotation[0, 0],
                rotation[1, 0],
                rotation[2, 0],
                rotation[0, 1],
                rotation[1, 1],
                rotation[2, 1],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _rebuild_rotation(pose9d: Any) -> np.ndarray:
        """Rebuild an orthonormal 3x3 rotation from a 9D pose's first two columns."""
        pose9d = np.asarray(pose9d, dtype=np.float64)
        col1 = pose9d[3:6].copy()
        col1_norm = float(np.linalg.norm(col1))
        if col1_norm < 1e-8:
            raise ValueError("TCP 9D pose first rotation column has near-zero length")
        col1 /= col1_norm
        col2 = pose9d[6:9].copy()
        col2 -= np.dot(col1, col2) * col1
        col2_norm = float(np.linalg.norm(col2))
        if col2_norm < 1e-8:
            raise ValueError("TCP 9D pose first two rotation columns are collinear")
        col2 /= col2_norm
        return np.column_stack([col1, col2, np.cross(col1, col2)])

    @staticmethod
    def pose9d_to_se3(pose9d: Any) -> Any:
        """Policy 9D TCP pose [xyz, rotation col1, col2] -> SE3."""
        pin = _load_pinocchio()
        pose9d = np.asarray(pose9d, dtype=np.float64)
        if pose9d.size < 9 or not np.all(np.isfinite(pose9d[:9])):
            raise ValueError(f"invalid TCP 9D pose: {pose9d}")
        return pin.SE3(TCPFK._rebuild_rotation(pose9d[:9]), pose9d[:3])

    @staticmethod
    def mat4_to_pose9d(transform: Any) -> np.ndarray:
        """4x4 TCP transform -> 9D pose [xyz, col1(3), col2(3)]."""
        matrix = np.asarray(transform, dtype=np.float64)
        if matrix.shape != (4, 4):
            raise ValueError(f"TCP transform must be 4x4, got {matrix.shape}")
        return np.array(
            [
                matrix[0, 3],
                matrix[1, 3],
                matrix[2, 3],
                matrix[0, 0],
                matrix[1, 0],
                matrix[2, 0],
                matrix[0, 1],
                matrix[1, 1],
                matrix[2, 1],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def pose9d_to_mat4(pose9d: Any) -> np.ndarray:
        """9D TCP pose -> 4x4 homogeneous transform."""
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = TCPFK._rebuild_rotation(pose9d)
        matrix[:3, 3] = np.asarray(pose9d[:3], dtype=np.float64)
        return matrix

    def _fk_se3(self, joints6: Any) -> Any:
        values = np.asarray(joints6, dtype=np.float64)
        if values.size < 6 or not np.all(np.isfinite(values[:6])):
            raise ValueError(f"invalid aubo joint vector: {joints6}")
        pin = self._pin
        q = self.neutral.copy()
        q[:6] = values[:6]
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return self.data.oMf[self.w3_id].act(self.T_flange_to_tcp)

    def fk_se3(self, joints6: Any) -> Any:
        """URDF FK: 6 joints -> SE3 of flange + TCP offset in the base frame."""
        return self._fk_se3(joints6)

    def fk_mat4(self, joints6: Any) -> np.ndarray:
        """q(6,) -> 4x4 TCP pose including the tool offset, in the base frame."""
        se3 = self._fk_se3(joints6)
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = np.asarray(se3.rotation, dtype=np.float64)
        matrix[:3, 3] = np.asarray(se3.translation, dtype=np.float64)
        return matrix

    def fk_tcp_9d(self, joints6: Any) -> np.ndarray:
        """URDF FK: 6 joints -> 9D TCP pose including the tool offset (base frame)."""
        return self._se3_to_9d(self._fk_se3(joints6))


class TCPIK:
    """Pinocchio TCP IK: target TCP SE3 -> 6 joints via damped least squares.

    The target TCP pose is converted to the wrist3_Link flange pose, then solved
    with the analytic Jacobian of that frame.  The two gripper prismatic joints
    stay at neutral; only the six arm joints are optimised.
    """

    #: Frame-to-frame joint jump guard (rad), matching the source driver.
    MAX_JOINT_JUMP = np.deg2rad(35.0)

    def __init__(
        self,
        tcp_fk: TCPFK,
        *,
        max_iterations: int = 100,
        damping: float = 1e-6,
        step_size: float = 0.2,
        position_tolerance: float = 1e-4,
        rotation_tolerance: float = 1e-3,
    ) -> None:
        self._pin = tcp_fk._pin
        self.model = tcp_fk.model
        self.data = self.model.createData()
        self.w3_id = tcp_fk.w3_id
        self.T_flange_to_tcp = tcp_fk.T_flange_to_tcp
        self.neutral = self._pin.neutral(self.model)
        self.max_iterations = int(max_iterations)
        self.damping = float(damping)
        self.step_size = float(step_size)
        self.position_tolerance = float(position_tolerance)
        self.rotation_tolerance = float(rotation_tolerance)
        self.lower = np.asarray(self.model.lowerPositionLimit[:6], dtype=np.float64).copy()
        self.upper = np.asarray(self.model.upperPositionLimit[:6], dtype=np.float64).copy()
        self.last_info: dict[str, Any] = {}
        if self.max_iterations <= 0:
            raise ValueError("ik_max_iterations must be greater than 0")
        if self.damping <= 0.0 or self.step_size <= 0.0:
            raise ValueError("ik_damping and ik_step_size must be greater than 0")
        if self.position_tolerance <= 0.0 or self.rotation_tolerance <= 0.0:
            raise ValueError("IK convergence tolerances must be greater than 0")

    def solve(self, target_pose9d: Any, seed_q6: Any) -> np.ndarray | None:
        """Return 6 joints; return None when not converged (reason in ``last_info``)."""
        pin = self._pin
        target = TCPFK.pose9d_to_se3(target_pose9d)
        # Target TCP pose -> flange pose (the IK reference frame is wrist3_Link).
        target = target.act(self.T_flange_to_tcp.inverse())
        seed_q6 = np.asarray(seed_q6, dtype=np.float64)
        if seed_q6.size < 6 or not np.all(np.isfinite(seed_q6[:6])):
            raise ValueError(f"invalid IK seed: {seed_q6}")
        q = self.neutral.copy()
        q[:6] = np.clip(seed_q6[:6], self.lower, self.upper)
        eye6 = np.eye(6)
        position_error = float("nan")
        rotation_error = float("nan")
        for iteration in range(self.max_iterations):
            pin.forwardKinematics(self.model, self.data, q)
            pin.updateFramePlacements(self.model, self.data)
            current = self.data.oMf[self.w3_id]
            current_to_target = current.actInv(target)
            error = pin.log6(current_to_target).vector
            position_error = float(
                np.linalg.norm(current.translation - target.translation)
            )
            rotation_error = float(
                np.linalg.norm(pin.log3(current.rotation.T @ target.rotation))
            )
            if (
                position_error <= self.position_tolerance
                and rotation_error <= self.rotation_tolerance
            ):
                self.last_info = {
                    "converged": True,
                    "iterations": iteration,
                    "position_error": position_error,
                    "rotation_error": rotation_error,
                }
                return q[:6].copy()

            jacobian = pin.computeFrameJacobian(
                self.model, self.data, q, self.w3_id, pin.ReferenceFrame.LOCAL
            )[:, :6]
            jacobian = -pin.Jlog6(current_to_target.inverse()) @ jacobian
            velocity = -jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + self.damping * eye6, error
            )
            if not np.all(np.isfinite(velocity)):
                break
            tangent = np.zeros(self.model.nv, dtype=np.float64)
            tangent[:6] = velocity
            q = pin.integrate(self.model, q, tangent * self.step_size)
            q[:6] = np.clip(q[:6], self.lower, self.upper)

        self.last_info = {
            "converged": False,
            "iterations": self.max_iterations,
            "position_error": position_error,
            "rotation_error": rotation_error,
        }
        return None

    def solve_action(self, raw_pose: Any, seed_q6: Any) -> np.ndarray | None:
        """10D absolute TCP [9D pose, gripper] -> [6 joints(rad), gripper]."""
        q = self.solve(raw_pose[:9], seed_q6)
        if q is None:
            return None
        return np.concatenate([q, [raw_pose[9]]])

    @staticmethod
    def check_jump(cur_action: Any, pre_action: Any) -> tuple[bool, float]:
        """Frame-to-frame joint jump check, returning ``(exceeded, max_jump_rad)``."""
        if pre_action is None or np.all(np.asarray(pre_action)[:6] == 0.0):
            return False, 0.0
        jump = float(np.max(np.abs(np.asarray(cur_action)[:6] - np.asarray(pre_action)[:6])))
        return jump > TCPIK.MAX_JOINT_JUMP, jump


class TcpIkEngine:
    """Single-arm TCP IK engine on absolute SDK base-frame TCP targets.

    The target is expressed in the right arm's AUBO base frame, whose axes are
    the shared world axes (+x forward, +y left, +z up).  The underlying solver
    carries the TCP tool offset and knows nothing about base placement, so no
    frame conversion happens in this class; world-frame callers go through
    ``AuboKinematics``.
    """

    def __init__(
        self,
        urdf_path: str | os.PathLike[str] | None = None,
        package_dir: str | os.PathLike[str] | None = None,
        meshes_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.fkik_right = TCPFK(
            urdf_path=urdf_path, package_dir=package_dir, meshes_dir=meshes_dir
        )
        self.ik_right = TCPIK(self.fkik_right)
        self.limits_right = (
            np.asarray(self.fkik_right.get_lower_limits(), dtype=np.float64),
            np.asarray(self.fkik_right.get_upper_limits(), dtype=np.float64),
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
        """Solve one frame; return ``(q_sol(6,), ok_right, viol_right)``.

        ``T_r`` is a 4x4 TCP target in the right arm's base frame and ``seed_q``
        is a 6-joint seed in radians; NaN falls back to ``home_q``.  If the arm
        fails to converge or ends up outside its joint limits, it falls back to
        ``seed_q`` untouched, so a failed frame is reported through ``ok_right``
        rather than through a misplaced solution.
        """
        seed_q = np.asarray(seed_q, dtype=np.float64)
        if np.any(np.isnan(seed_q)):
            seed_q = self.home_q.copy()

        seed_r = seed_q[:6]
        target = TCPFK.mat4_to_pose9d(T_r)
        q_r = None
        try:
            q_r = self.ik_right.solve(target, seed_r)
        except (ValueError, np.linalg.LinAlgError):
            q_r = None
        viol_r = np.array([], dtype=int)
        ok_r = False
        if q_r is not None and np.all(np.isfinite(q_r)):
            q_r = np.asarray(q_r, dtype=np.float64)
            viol_r = self._violating_joints(q_r, self.limits_right)
            ok_r = len(viol_r) == 0

        if not ok_r:
            return seed_q.copy(), False, viol_r
        return q_r, True, viol_r


class AuboKinematics:
    """Policy-facing kinematics: world-frame TCP poses over the AUBO arm solver."""

    def __init__(
        self,
        engine: Any = None,
        *,
        urdf_path: str | os.PathLike[str] | None = None,
        package_dir: str | os.PathLike[str] | None = None,
        meshes_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self._engine = (
            TcpIkEngine(
                urdf_path=urdf_path,
                package_dir=package_dir,
                meshes_dir=meshes_dir,
            )
            if engine is None
            else engine
        )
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
    "AUBO_HOME",
    "AuboKinematics",
    "DEFAULT_URDF_NAME",
    "RIGHT_ARM_HOME",
    "T_WORLD_FROM_ARM",
    "TCP_OFFSET_POS",
    "TCP_OFFSET_QUAT",
    "TCPFK",
    "TCPIK",
    "TcpIkEngine",
    "interpolate_joints",
    "rotation_from_rpy",
    "rpy_from_rotation",
]
