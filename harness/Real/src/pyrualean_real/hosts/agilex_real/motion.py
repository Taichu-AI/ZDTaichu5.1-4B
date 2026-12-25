"""Translate RoboTwin waypoints into native PyRUA moves, including for dry runs."""
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from pyrualean_real.hosts.robotwin_adapter.actions import waypoint_indices
from pyrualean_real.hosts.robotwin_adapter.frames import vector
from .config import ARM_SPEED_SCALE, MIN_MOVE_SAMPLES

from pyrualean._backend import ToolError as NativeError
from ..real_robot_common import tools
from .native.kinematics import ARM_LAYOUT, AgilexAlohaKinematics

SIDES = ("left", "right")


class PlanFailure(RuntimeError):
    """The native planner rejected a waypoint before publication."""

    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details


def failure_feedback(exc):
    """Keep native wording separate from actionable advice for the next attempt."""
    hint = str(exc)
    details = exc.details if isinstance(exc, PlanFailure) else {}
    if isinstance(exc, ValueError):
        kind = "invalid_argument"
        advice = "Check the pose, finite coordinates, quaternion [w,x,y,z] and gripper range."
    elif "joint jump" in hint:
        kind = "joint_jump"
        if details.get("total_waypoints") == 1:
            advice = ("For a long move use substeps=25 or 0 instead of 1. "
                      "If the jump persists, change the approach or orientation.")
        else:
            advice = ("Check quaternion composition and choose a different approach or "
                      "intermediate pose. Use substeps=0 if the path was sparsely sampled.")
    elif "joint limit" in hint:
        kind = "joint_limit"
        advice = "Change wrist orientation or choose a closer goal or a different arm."
    elif "IK failed" in hint:
        kind = "ik_failed"
        advice = ("Check the EEF target and quaternion. Try a different approach, orientation "
                  "or arm. More substeps alone may not resolve an unreachable pose.")
    else:
        kind = "planning_error"
        advice = "Review the reported constraint and change the request before retrying."
    return dict(error_type=kind, hint=hint, suggestion=advice, **details)


def motion(name, args, state):
    side = args["arm"]
    if side not in SIDES:
        raise ValueError("invalid side")
    if name in ("release", "set_gripper"):
        return "set_gripper", dict(arm=side, val=args["val"])
    if name == "rotate_wrist":
        pose = state[side+"_eef_pose"]
        r = Rotation.from_euler("z", args["delta_yaw_deg"], degrees=True)
        quat = (r * Rotation.from_quat(np.roll(pose[3:], -1))).as_quat()
        xyz, quat = pose[:3], np.roll(quat, 1).tolist()
    elif name == "move_to":
        xyz, quat = args["xyz"], args.get("quat")
    else:
        raise ValueError("unsupported primitive")
    return "move_to", dict(arm=side, xyz=xyz, quat=quat, substeps=args.get("substeps", 25),
                           gripper=args.get("gripper"))


class Preview(AgilexAlohaKinematics):
    """Use native dry-run validation, carrying the solved joints to the next waypoint."""
    execute = False
    published = 0

    def __init__(self, joints):
        super().__init__()
        self.joints = np.concatenate([joints[s] for s in SIDES])

    def read(self, *, images):
        return SimpleNamespace(joints=self.joints)

    def solve_translation(self, *args, **kwargs):
        self.joints = super().solve_translation(*args, **kwargs)
        return self.joints


def move(env, kin, target):
    return tools.move_to(env, kin, tools.MotionSettings(), layout=ARM_LAYOUT,
                         remaining=sys.maxsize, **target)


def targets(snap, params):
    side = params["arm"]
    pose = snap.robot[side+"_eef_pose"]
    start = np.array(pose[:3])
    end = vector(params["xyz"], 3)
    quat = params.get("quat")
    rotations = Rotation.from_quat(np.roll([pose[3:], pose[3:] if quat is None else quat], -1, axis=1))
    angle = (rotations[0].inv()*rotations[1]).magnitude()
    count = max(1, int(np.ceil(max(np.linalg.norm(end-start)/.01, np.degrees(angle)/3)-1e-9)))
    times = (waypoint_indices(count, params.get("substeps", 25))+1)/count
    for t, r in zip(times, Slerp([0, 1], rotations)(times)):
        point = dict(params, xyz=start+t*(end-start), quat=np.roll(r.as_quat(), 1))
        intent = snap.frames.intent("move_to", point, snap.robot)
        # Native PyRUA expresses TCP goals in its 400 mm base frame.
        xyz = np.array(intent["tcp_xyz_m"]) - snap.frames.base_shift(side)
        pitch, yaw, roll = tools.tcp_pitch_yaw_roll_deg(np.array(intent["tcp_rotation"]))
        yield dict(arm=side, xyz=xyz.tolist(), pitch=pitch, yaw=yaw, roll=roll,
                   gripper=intent.get("opening_m") if t == 1 else None)


def continuous_path(start, knots):
    """Resample the joint polyline with one quintic speed ramp at each end."""
    settings = tools.MotionSettings()
    points = np.vstack([start, *knots])
    lengths = np.max(np.abs(np.diff(points, axis=0)), axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths > np.deg2rad(settings.max_jump_deg)):
        raise PlanFailure("joint jump exceeds native limit")
    # Max-joint distance bounds every joint, even across a waypoint boundary.
    distance = np.r_[0., np.cumsum(lengths)]
    keep = np.r_[True, np.diff(distance) > 0]
    distance, points = distance[keep], points[keep]
    if len(points) == 1:
        return points[:0]
    if not 0 < ARM_SPEED_SCALE <= 1:
        raise ValueError("ARM_SPEED_SCALE must be in (0, 1]")
    # Stretch both cruise and ramps while keeping PyRUA's command rate unchanged.
    step = np.deg2rad(settings.max_step_deg * ARM_SPEED_SCALE)
    ticks = int(np.ceil(distance[-1] / step))
    ramp = min(int(np.ceil(10 / ARM_SPEED_SCALE)), ticks)
    n = max(MIN_MOVE_SAMPLES, ticks + ramp)
    # Distribute tiny corrections over a full rise and fall without a speed spike.
    if n > ticks + ramp:
        ramp = n // 2
    phase = (np.arange(n) + .5) / ramp
    u = np.minimum(1., np.minimum(phase, phase[::-1]))
    speed = u**3 * (10 - 15*u + 6*u**2)
    samples = np.cumsum(speed)
    samples *= distance[-1] / samples[-1]
    samples[-1] = distance[-1]
    return np.column_stack([np.interp(samples, distance, q) for q in points.T])


class Plan:
    def __init__(self, log):
        self.log = log
        self.ready = False

    def prepare(self, snap, action, params):
        self.ready = False
        self.snap, self.action, self.params = snap, action, params
        self.side = params["arm"]
        intent = snap.frames.intent(action, params, snap.robot)
        self.segments = []
        self.knots = []
        self.path = np.empty((0, 12))
        if action == "move_to":
            preview = Preview(snap.joints)
            self.start = preview.joints.copy()
            waypoints = list(targets(snap, params))
            for index, target in enumerate(waypoints, 1):
                previous = preview.joints.copy()
                try:
                    move(preview, preview, target)
                except NativeError as exc:
                    details = dict(failed_waypoint=index, total_waypoints=len(waypoints))
                    if "joint jump" in exc.message:
                        delta = np.abs(np.degrees(preview.joints - previous))[ARM_LAYOUT.arm_joints[self.side]]
                        details.update(joint=int(delta.argmax()) + 1,
                                       jump_deg=round(float(delta.max()), 2),
                                       max_jump_deg=tools.MotionSettings().max_jump_deg)
                    raise PlanFailure(str(exc), **details) from exc
                self.knots.append(preview.joints.copy())
                self.segments.append(target)
            self.path = continuous_path(self.start, self.knots)
            self.goal = np.eye(4)
            self.goal[:3, :3] = intent["tcp_rotation"]
            self.goal[:3, 3] = np.array(intent["tcp_xyz_m"]) - snap.frames.base_shift(self.side)
        self.commands = len(self.path)
        self.waypoints = len(self.segments) or 1
        self.log("plan", intent=intent, waypoints=self.waypoints, commands=self.commands)
        self.ready = True
