"""Atomic TCP motion, gripper control and joint-space helpers for real robots."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, isfinite, radians
from time import monotonic
from typing import Any, Protocol

import numpy as np

from pyrualean._backend import EpisodeFinished, ToolError

#: ``home`` counts as reached once every joint is this close to its start angle, in radians.
HOME_TOL_RAD = 0.01


class JointObservation(Protocol):
    """The fields a motion tool reads from one feedback sample."""

    joints: tuple[float, ...]
    joint_received_at: float
    grippers: dict[str, tuple[float, float]]


class RobotEnv(Protocol):
    """Feedback and command transport a real robot host provides."""

    published: int
    execute: bool

    def read(
        self, *, images: bool = True, after: float = -1.0, timeout: float | None = None
    ) -> JointObservation: ...

    def send_joints(
        self, path: Sequence[Sequence[float]], extra_joints: Sequence[float] = ()
    ) -> float | None: ...

    def send_gripper(self, arm: str, value: float) -> None: ...

    def cancel(self) -> None: ...


class ArmKinematics(Protocol):
    """World-frame FK/IK a real robot kinematics backend provides."""

    def forward(self, arm: str, joints: Sequence[float]) -> np.ndarray: ...

    def solve_translation(
        self,
        arm: str,
        xyz: Sequence[float],
        joints: Sequence[float],
        *,
        rotation: np.ndarray | None = None,
    ) -> np.ndarray: ...


@dataclass(frozen=True)
class ArmLayout:
    """Per-arm joint slices inside one flat joint vector."""

    arm_joints: dict[str, slice]

    def __post_init__(self) -> None:
        if not self.arm_joints:
            raise ValueError("arm layout needs at least one arm")
        spans: list[tuple[int, int, str]] = []
        for arm, span in self.arm_joints.items():
            if not isinstance(arm, str) or not arm:
                raise ValueError("arm names must be non-empty strings")
            if not isinstance(span, slice) or span.step not in (None, 1):
                raise ValueError(f"{arm}: joint span must be a contiguous slice")
            start, stop = span.start, span.stop
            if not isinstance(start, int) or not isinstance(stop, int):
                raise ValueError(f"{arm}: joint slice needs integer start and stop")
            if start < 0 or stop <= start:
                raise ValueError(f"{arm}: empty or negative joint slice")
            for other_start, other_stop, other in spans:
                if start < other_stop and other_start < stop:
                    raise ValueError(f"{arm} and {other} joint slices overlap")
            spans.append((start, stop, arm))

    @property
    def arms(self) -> tuple[str, ...]:
        """Arm names in layout order."""

        return tuple(self.arm_joints)

    @property
    def n_arm_joints(self) -> int:
        """Number of leading joints covered by the arm slices."""

        return max(int(span.stop) for span in self.arm_joints.values())

    def slice_for(self, arm: str) -> slice:
        """The joint slice of ``arm``; an unknown name raises ``ValueError``."""

        try:
            return self.arm_joints[arm]
        except KeyError as exc:
            raise ValueError(f"unknown arm {arm!r}; known: {self.arms}") from exc


@dataclass(frozen=True)
class MotionSettings:
    max_step_deg: float = 0.5
    max_jump_deg: float = 35.0
    settle_timeout: float = 1.0
    position_tolerance_m: float = 0.005
    orientation_tolerance_deg: float = 2.0

    def __post_init__(self) -> None:
        if not all(isfinite(value) and value > 0 for value in vars(self).values()):
            raise ValueError("motion limits and timeouts must be positive and finite")


@dataclass(frozen=True)
class WorkspaceBounds:
    """Axis-aligned xyz safety box in the shared world frame, in metres."""

    lower: tuple[float, float, float]
    upper: tuple[float, float, float]

    def __post_init__(self) -> None:
        for name, bound in (("lower", self.lower), ("upper", self.upper)):
            if len(bound) != 3 or not all(isfinite(value) for value in bound):
                raise ValueError(f"workspace {name} bound needs three finite metres")
        if any(lo > hi for lo, hi in zip(self.lower, self.upper)):
            raise ValueError("workspace lower bound exceeds its upper bound")

    @classmethod
    def from_dict(cls, data: Any, source: str) -> WorkspaceBounds:
        """Read per-axis [min, max] pairs from one JSON object; malformed data raises ValueError."""
        if not isinstance(data, dict):
            raise ValueError(f"{source}: workspace bounds need a mapping with x/y/z keys")
        pairs: dict[str, list[float]] = {}
        for axis in ("x", "y", "z"):
            pair = data.get(axis)
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(f"{source}: workspace '{axis}' needs a [min, max] pair in metres")
            try:
                pairs[axis] = [float(value) for value in pair]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{source}: workspace '{axis}' bounds must be numbers") from exc
        return cls(
            lower=tuple(pairs[axis][0] for axis in ("x", "y", "z")),
            upper=tuple(pairs[axis][1] for axis in ("x", "y", "z")),
        )

    def check(self, tool: str, xyz: list[float], name: str = "target") -> None:
        """Raise ToolError when any axis falls outside the box."""
        outside = [
            f"{axis}={value:g} outside [{lo:g}, {hi:g}]"
            for axis, value, lo, hi in zip(("x", "y", "z"), xyz, self.lower, self.upper)
            if not lo <= value <= hi
        ]
        if outside:
            raise ToolError(tool, f"{name} outside the workspace bounds: " + "; ".join(outside))


@dataclass(frozen=True)
class ArmWorkspace:
    """One safety box per arm, in the shared world frame, in metres.

    The robot configuration's ``workspace`` section maps each arm to its
    own per-axis inclusive [min, max] extents::

        {"left": {"x": [0, 1.0], "y": [0, 0.4], "z": [0.05, 0.4]},
         "right": {"x": [0, 1.0], "y": [0, 0.4], "z": [-0.4, -0.05]}}

    A mapping with the axes directly is one box shared by both arms::

        {"x": [-0.6, 0.6], "y": [-0.5, 0.5], "z": [-0.5, 0.5]}
    """

    boxes: dict[str, WorkspaceBounds]

    def __post_init__(self) -> None:
        if not self.boxes:
            raise ValueError("workspace bounds need at least one box")

    @classmethod
    def from_mapping(cls, data, *, arms: Sequence[str], source="workspace") -> ArmWorkspace:
        """Read per-arm boxes or a shared box from the inline YAML mapping."""
        path = source
        if not isinstance(data, dict):
            raise ValueError(f"{path}: workspace bounds need a mapping")
        arm_names = tuple(arms)
        if not arm_names:
            raise ValueError(f"{path}: workspace bounds need the arm names")
        per_arm = {arm: data[arm] for arm in arm_names if arm in data}
        if not per_arm:
            shared = WorkspaceBounds.from_dict(data, str(path))
            return cls(boxes={arm: shared for arm in arm_names})
        if any(axis in data for axis in ("x", "y", "z")):
            raise ValueError(f"{path}: workspace bounds mix per-arm boxes with top-level x/y/z")
        missing = [arm for arm in arm_names if arm not in per_arm]
        if missing:
            raise ValueError(f"{path}: workspace bounds need a box for {missing}")
        unknown = sorted(set(data) - set(arm_names))
        if unknown:
            raise ValueError(f"{path}: workspace bounds name unknown arm(s) {unknown}")
        return cls(
            boxes={
                arm: WorkspaceBounds.from_dict(per_arm[arm], f"{path} '{arm}'")
                for arm in arm_names
            }
        )

    def check(self, tool: str, arm: str, xyz: list[float]) -> None:
        """Raise ToolError when the target falls outside the box of that arm."""
        box = self.boxes.get(arm)
        if box is None:
            raise ToolError(tool, f"no workspace bounds for arm {arm!r}")
        box.check(tool, xyz, name=f"{arm} arm target")


def rotation_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """RPY in radians -> rotation matrix with R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def rpy_from_rotation(rotation: np.ndarray) -> tuple[float, float, float]:
    """Rotation matrix -> (roll, pitch, yaw) in radians, the inverse of ``rotation_from_rpy``.

    At the gimbal-lock poles (pitch = +-90 degrees) roll is reported as 0 and
    yaw absorbs the combined turn about the vertical axis.
    """
    r = np.asarray(rotation, dtype=float)
    horizontal = float(np.hypot(r[0, 0], r[1, 0]))
    pitch = float(np.arctan2(-r[2, 0], horizontal))
    if horizontal < 1e-9:
        return 0.0, pitch, float(np.arctan2(-r[0, 1], r[1, 1]))
    return float(np.arctan2(r[2, 1], r[2, 2])), pitch, float(np.arctan2(r[1, 0], r[0, 0]))


def tcp_pitch_yaw_roll_deg(rotation: np.ndarray) -> tuple[float, float, float]:
    """World-frame 3x3 TCP rotation -> (pitch, yaw, roll) in degrees.

    The same R = Rz(yaw) Ry(pitch) Rx(roll) composition ``move_to`` takes.
    """
    roll, pitch, yaw = rpy_from_rotation(rotation)
    return (
        float(np.rad2deg(pitch)),
        float(np.rad2deg(yaw)),
        float(np.rad2deg(roll)),
    )


def quat_from_rotation(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """World-frame 3x3 rotation -> unit quaternion ``[w, x, y, z]``.

    The sign is canonicalised so the first non-zero component is positive,
    making ``q`` and ``-q`` report the same orientation identically.
    """
    r = np.asarray(rotation, dtype=float)
    trace = float(np.trace(r))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    quat = np.array([w, x, y, z], dtype=float)
    norm = float(np.linalg.norm(quat))
    if norm == 0.0:
        return (1.0, 0.0, 0.0, 0.0)
    quat /= norm
    for value in quat:
        if value != 0.0:
            if value < 0.0:
                quat = -quat
            break
    return (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))


def rotation_from_quat(quat: Sequence[float]) -> np.ndarray:
    """Unit quaternion ``[w, x, y, z]`` -> 3x3 rotation matrix (normalised on input)."""
    values = np.asarray(quat, dtype=float).reshape(-1)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("quat must contain four finite numbers [w, x, y, z]")
    norm = float(np.linalg.norm(values))
    if norm < 1e-12:
        raise ValueError("quat must be a non-zero rotation")
    w, x, y, z = values / norm
    return np.array(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ]
    )


def tcp_quat(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """World-frame 3x3 TCP rotation -> unit quaternion ``[w, x, y, z]``."""
    return quat_from_rotation(rotation)


def interpolate_joints(
    current: np.ndarray,
    target: np.ndarray,
    max_step_deg: float,
    max_steps: int,
    *,
    tool: str = "move_to",
) -> np.ndarray:
    """Exclude the start point and enforce the angular limit at each published step."""
    delta = float(np.max(np.abs(target - current)))
    limit = radians(max_step_deg)
    if limit <= 0:
        raise ValueError("joint interpolation needs a positive step in radians")
    required = delta / limit
    if not isfinite(required):
        raise ToolError(tool, "joint path exceeds the command budget")
    steps = ceil(required)
    if steps > max_steps:
        raise ToolError(tool, f"joint path needs {steps} commands with {max_steps} available")
    return np.linspace(current, target, steps + 1)[1:]


def _rotation_error_deg(actual: np.ndarray, goal: np.ndarray) -> float:
    """Angle between the actual and the goal 3x3 TCP rotation, in degrees."""
    relative = actual[:3, :3].T @ goal[:3, :3]
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.rad2deg(np.arccos(cosine)))


def _rpy_deg(rotation: np.ndarray) -> dict[str, float]:
    """World-frame 3x3 TCP rotation -> roll / pitch / yaw in degrees."""
    roll, pitch, yaw = rpy_from_rotation(rotation)
    return {
        "roll": float(np.rad2deg(roll)),
        "pitch": float(np.rad2deg(pitch)),
        "yaw": float(np.rad2deg(yaw)),
    }


def _pose_reached(actual: np.ndarray, goal: np.ndarray, settings: MotionSettings) -> bool:
    if np.linalg.norm(actual[:3, 3] - goal[:3, 3]) > settings.position_tolerance_m:
        return False
    return _rotation_error_deg(actual, goal) <= settings.orientation_tolerance_deg


def _arm_joints(layout: ArmLayout, joints: Sequence[float]) -> np.ndarray:
    return np.asarray(joints[: layout.n_arm_joints], dtype=float)


def _extra_joints(layout: ArmLayout, joints: Sequence[float]) -> tuple[float, ...]:
    return tuple(joints[layout.n_arm_joints :])


def _wait_for_target(
    env: RobotEnv,
    kin: ArmKinematics,
    settings: MotionSettings,
    layout: ArmLayout,
    arm: str,
    goal: np.ndarray,
    sent_at: float,
    *,
    tool: str = "move_to",
) -> tuple[np.ndarray, bool]:
    deadline = monotonic() + settings.settle_timeout
    last_pose = None
    while (remaining := deadline - monotonic()) > 0:
        try:
            observed = env.read(images=False, after=sent_at, timeout=remaining)
        except TimeoutError:
            break
        sent_at = observed.joint_received_at
        last_pose = kin.forward(arm, _arm_joints(layout, observed.joints))
        if _pose_reached(last_pose, goal, settings):
            return last_pose, True
    if last_pose is None:
        raise ToolError(tool, "no new joint feedback arrived after commands were published")
    return last_pose, False


def _execute_pose(
    env: RobotEnv,
    kin: ArmKinematics,
    settings: MotionSettings,
    observed: JointObservation,
    *,
    tool: str,
    layout: ArmLayout,
    arm: str,
    xyz: list[float],
    gripper: float | None,
    quat: Sequence[float] | None = None,
    pitch: float | None = None,
    yaw: float | None = None,
    roll: float | None = None,
    orientation_format: str = "quat",
    remaining: int,
) -> dict:
    """Solve, publish and verify one full-pose move from one feedback sample."""
    current = _arm_joints(layout, observed.joints)
    actual = kin.forward(arm, current)
    goal = actual.copy()
    goal[:3, 3] = xyz
    has_angle = any(angle is not None for angle in (pitch, yaw, roll))
    if quat is not None and has_angle:
        raise ValueError("give quat or pitch/yaw/roll, not both")
    rotation = None
    if quat is not None:
        goal[:3, :3] = rotation_from_quat(quat)
        rotation = goal[:3, :3]
    elif has_angle:
        roll_rad, pitch_rad, yaw_rad = rpy_from_rotation(actual[:3, :3])
        if roll is not None:
            roll_rad = radians(roll)
        if pitch is not None:
            pitch_rad = radians(pitch)
        if yaw is not None:
            yaw_rad = radians(yaw)
        goal[:3, :3] = rotation_from_rpy(roll_rad, pitch_rad, yaw_rad)
        rotation = goal[:3, :3]
    target = kin.solve_translation(arm, xyz, current, rotation=rotation)
    jump = float(np.rad2deg(np.max(np.abs(target - current))))
    if jump > settings.max_jump_deg:
        raise ToolError(tool, f"joint jump {jump:.2f}° exceeds {settings.max_jump_deg:g}°")
    if not _pose_reached(kin.forward(arm, target), goal, settings):
        raise ToolError(tool, "IK solution failed the FK pose check")

    joint_budget = remaining - int(gripper is not None)
    path = interpolate_joints(current, target, settings.max_step_deg, joint_budget, tool=tool)
    before = env.published
    reached = None
    gripper_sent = False
    if env.execute:
        sent_at = env.send_joints(path, _extra_joints(layout, observed.joints))
        if sent_at is None:
            reached = _pose_reached(actual, goal, settings)
        else:
            actual, reached = _wait_for_target(
                env, kin, settings, layout, arm, goal, sent_at, tool=tool
            )
        if reached and gripper is not None:
            env.send_gripper(arm, gripper)
            gripper_sent = True
    result = {
        "arm": arm,
        "target_xyz_m": xyz,
        "actual_xyz_m": actual[:3, 3].tolist(),
        "reached": reached,
        "planned_joint_steps": len(path),
        "published": env.published - before,
        "gripper_sent": gripper_sent,
        "dry_run": not env.execute,
    }
    error_deg = _rotation_error_deg(actual, goal)
    if orientation_format == "quat":
        result["target_quat"] = list(quat_from_rotation(goal[:3, :3]))
        result["actual_quat"] = list(quat_from_rotation(actual[:3, :3]))
        result["orientation_error_deg"] = error_deg
    elif orientation_format == "rpy":
        result["target_rpy_deg"] = _rpy_deg(goal[:3, :3])
        result["actual_rpy_deg"] = _rpy_deg(actual[:3, :3])
        result["rpy_error_deg"] = error_deg
    else:
        raise ValueError(
            f"orientation_format must be 'rpy' or 'quat', got {orientation_format!r}"
        )
    return result


def move_to(
    env: RobotEnv,
    kin: ArmKinematics,
    settings: MotionSettings,
    *,
    layout: ArmLayout,
    arm: str,
    xyz: list[float],
    gripper: float | None,
    quat: Sequence[float] | None = None,
    pitch: float | None = None,
    yaw: float | None = None,
    roll: float | None = None,
    workspace: ArmWorkspace | None = None,
    orientation_format: str = "quat",
    remaining: int,
) -> dict:
    """Move one TCP to a world position and report pose error in ``orientation_format``."""
    if arm not in layout.arms:
        raise ToolError("move_to", f"arm must be one of {layout.arms}, got {arm!r}")
    if orientation_format not in ("rpy", "quat"):
        raise ValueError(
            f"orientation_format must be 'rpy' or 'quat', got {orientation_format!r}"
        )
    if quat is not None and any(angle is not None for angle in (pitch, yaw, roll)):
        raise ValueError("give quat or pitch/yaw/roll, not both")
    if quat is not None:
        rotation_from_quat(quat)
    # Reject out-of-bounds targets before any feedback read, IK or publication.
    if workspace is not None:
        workspace.check("move_to", arm, xyz)
    observed = env.read(images=False)
    return _execute_pose(
        env,
        kin,
        settings,
        observed,
        tool="move_to",
        layout=layout,
        arm=arm,
        xyz=xyz,
        gripper=gripper,
        quat=quat,
        pitch=pitch,
        yaw=yaw,
        roll=roll,
        orientation_format=orientation_format,
        remaining=remaining,
    )


def rotate_wrist(
    env: RobotEnv,
    kin: ArmKinematics,
    settings: MotionSettings,
    *,
    layout: ArmLayout,
    arm: str,
    delta_yaw_deg: float,
    gripper: float | None = None,
    workspace: ArmWorkspace | None = None,
    orientation_format: str = "quat",
    remaining: int,
) -> dict:
    """Turn one TCP about the world z axis by a relative angle, keeping its position.

    The measured TCP position is kept and the orientation is rotated by
    ``delta_yaw_deg`` (degrees, world frame) about the world z axis.  The
    turned pose runs through :func:`move_to`'s workspace check, IK, joint-jump
    limit, interpolation and arrival feedback.
    """
    if arm not in layout.arms:
        raise ToolError("rotate_wrist", f"arm must be one of {layout.arms}, got {arm!r}")
    if orientation_format not in ("rpy", "quat"):
        raise ValueError(
            f"orientation_format must be 'rpy' or 'quat', got {orientation_format!r}"
        )
    delta = float(delta_yaw_deg)
    if not isfinite(delta):
        raise ToolError("rotate_wrist", "delta_yaw_deg must be finite")
    observed = env.read(images=False)
    pose = kin.forward(arm, _arm_joints(layout, observed.joints))
    xyz = [float(value) for value in pose[:3, 3]]
    if workspace is not None:
        workspace.check("rotate_wrist", arm, xyz)
    angle = radians(delta)
    c, s = np.cos(angle), np.sin(angle)
    turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    turned = quat_from_rotation(turn @ pose[:3, :3])
    return _execute_pose(
        env,
        kin,
        settings,
        observed,
        tool="rotate_wrist",
        layout=layout,
        arm=arm,
        xyz=xyz,
        gripper=gripper,
        quat=turned,
        orientation_format=orientation_format,
        remaining=remaining,
    )


def _joint_error(actual: np.ndarray, target: np.ndarray, moved: slice) -> float:
    """Largest remaining joint error, in radians, over the moved arm(s)."""
    return float(np.max(np.abs(np.asarray(actual)[moved] - np.asarray(target)[moved])))


def _wait_for_start_joints(
    env: RobotEnv,
    settings: MotionSettings,
    layout: ArmLayout,
    target: np.ndarray,
    moved: slice,
    sent_at: float,
) -> tuple[np.ndarray, bool]:
    deadline = monotonic() + settings.settle_timeout
    last_joints = None
    while (remaining := deadline - monotonic()) > 0:
        try:
            observed = env.read(images=False, after=sent_at, timeout=remaining)
        except TimeoutError:
            break
        sent_at = observed.joint_received_at
        last_joints = _arm_joints(layout, observed.joints)
        if _joint_error(last_joints, target, moved) <= HOME_TOL_RAD:
            return last_joints, True
    if last_joints is None:
        raise ToolError("home", "no new joint feedback arrived after commands were published")
    return last_joints, False


def home(
    env: RobotEnv,
    settings: MotionSettings,
    *,
    layout: ArmLayout,
    arm: str,
    start_joints: Sequence[float],
    remaining: int,
) -> dict:
    """Command the joints recorded at the first observation, without IK.

    Only the named arm's joints are substituted: the others keep the values
    measured now, so an unnamed arm is published exactly where it stands.
    """
    if arm not in (*layout.arms, "both"):
        raise ToolError(
            "home", f"arm must be one of {layout.arms} or 'both', got {arm!r}"
        )
    observed = env.read(images=False)
    current = _arm_joints(layout, observed.joints)
    start = np.asarray(start_joints, dtype=float)
    if start.shape != current.shape:
        raise ToolError(
            "home",
            f"the recorded start configuration needs {layout.n_arm_joints} arm joints",
        )
    moved = slice(0, layout.n_arm_joints) if arm == "both" else layout.arm_joints[arm]
    target = current.copy()
    target[moved] = start[moved]
    path = interpolate_joints(
        current, target, settings.max_step_deg, remaining, tool="home"
    )
    before = env.published
    reached = None
    if env.execute:
        sent_at = env.send_joints(path, _extra_joints(layout, observed.joints))
        if sent_at is None:
            reached = _joint_error(current, target, moved) <= HOME_TOL_RAD
        else:
            current, reached = _wait_for_start_joints(
                env, settings, layout, target, moved, sent_at
            )
    return {
        "arm": arm,
        "reached": reached,
        "max_joint_error_rad": _joint_error(current, target, moved),
        "planned_joint_steps": len(path),
        "published": env.published - before,
        "dry_run": not env.execute,
    }


def set_gripper(env: RobotEnv, *, arm: str, gripper: float, remaining: int) -> dict:
    if remaining < 1:
        raise EpisodeFinished("truncated")
    if env.execute:
        env.send_gripper(arm, gripper)
    return {
        "arm": arm,
        "requested": gripper,
        "published": int(env.execute),
        "dry_run": not env.execute,
    }
