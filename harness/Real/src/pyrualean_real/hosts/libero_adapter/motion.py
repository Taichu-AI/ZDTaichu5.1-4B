"""LIBERO motion semantics and feedback, independent of robot drivers."""
import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .frames import angle, angles, wrap


@dataclass(frozen=True)
class MotionPolicy:
    """Preserve each host's argument checks and orientation convergence rules."""

    checked_arguments: bool = True
    orientation_iterations: int = 16
    orientation_epsilon: float = 1e-6


CHECKED = MotionPolicy()
BOUNDED = MotionPolicy(False, 12, 1e-7)


def plan(name, args, start, *, stroke, policy=CHECKED):
    checked = policy.checked_arguments
    count = (args.get("steps", args.get("max_steps")) if checked
             else args.get("max_steps", args.get("steps")))
    grip = -1 if name == "release" else args["gripper"]
    if ((checked and type(count) is not int) or not 0 < count <= 10000
            or not -1 <= grip <= 1):
        raise ValueError("invalid step count or gripper")
    distance = (1 - grip) * stroke / 2
    if name in ("release", "set_gripper"):
        return distance, {}, []
    delta = np.asarray(args.get("xyz", start[:3, 3]), dtype=float if checked else None) - start[:3, 3]
    total = 1
    if checked or name in ("move_to", "move_pose"):
        step = args["step_clip"]
        scale = args.get("action_scale", step) if checked else args["action_scale"]
        if checked:
            if (delta.shape != (3,) or not np.isfinite(delta).all()
                    or not all(math.isfinite(n) and n > 0 for n in (step, scale))):
                raise ValueError("invalid translation")
        cap = min(step, scale)
        if not math.isfinite(cap) or cap <= 0:
            raise ValueError("invalid translation limit")
        total = max(total, math.ceil(np.linalg.norm(delta) / cap))
    initial = angles(start)
    targets, turns = {}, {}
    for axis in ("yaw", "pitch"):
        target = args.get("target_" + axis)
        if "delta_" + axis in args:
            target = initial[axis] + args["delta_" + axis]
        if target is None:
            continue
        cap = args.get(axis + "_step", args.get("yaw_step_clip", args["step_clip"]))
        if (not math.isfinite(cap) or cap <= 0 or (checked and not math.isfinite(target))):
            raise ValueError("invalid orientation" if checked else "invalid rotation limit")
        targets[axis] = target
        turns[axis] = wrap(target - initial[axis])
        total = max(total, math.ceil(abs(turns[axis]) / cap))
    path = []
    iterations = policy.orientation_iterations if checked or len(targets) == 2 else 1
    for i in range(1, min(total, count) + 1):
        pose = start.copy()
        pose[:3, 3] += delta * (i / total)
        converged = False
        for _ in range(iterations):
            error = 0.
            for axis, turn in turns.items():
                progress = turn * i / total if checked else turn * (i / total)
                residual = wrap(initial[axis] + progress - angle(pose, axis))
                error = max(error, abs(residual))
                rotation = Rotation.from_euler({"yaw": "z", "pitch": "x"}[axis], residual)
                pose[:3, :3] = rotation.as_matrix() @ pose[:3, :3]
            if error < policy.orientation_epsilon:
                converged = True
                break
        if checked and not converged:
            raise ValueError("unreachable combined orientation")
        if not checked and len(targets) == 2 and error > args["ori_tol"]:
            raise ValueError("combined orientation did not converge")
        path.append(pose)
    return distance, targets, path


def feedback(name, args, start, end, targets, steps, openings):
    result = dict(steps_used=steps)
    if name == "release":
        result.update(start_gripper_opening=openings[0], peak_gripper_opening=max(openings),
                      final_gripper_opening=openings[-1])
    elif name == "set_gripper":
        result.update(steps=steps, gripper=args["gripper"])
    elif name.startswith("rotate_"):
        axis = "yaw" if name == "rotate_wrist" else "pitch"
        result["start_" + axis] = angle(start, axis)
        result["target_" + axis] = targets[axis]
        result["final_" + axis] = angle(end, axis)
        result["final_err"] = wrap(targets[axis] - angle(end, axis))
    else:
        result.update(target_xyz=args["xyz"], final_eef_pos=end[:3, 3].tolist(),
                      final_dist_m=float(np.linalg.norm(end[:3, 3] - args["xyz"])),
                      final_pitch=angle(end, "pitch"), max_steps=args["max_steps"])
    return result
