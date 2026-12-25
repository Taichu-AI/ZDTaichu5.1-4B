"""Independent FK checks for the current joint and pose feedback."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from .frames import RECORDED_SEPARATION_M, TABLE_Z_M, tcp_rotation, vector

# Nominal geometry and limits transcribed from agilex_aloha_kinematics.py.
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


def link_frames(side, joints, separation_m=RECORDED_SEPARATION_M):
    if not np.isfinite(separation_m) or separation_m <= 0:
        raise ValueError("invalid base separation")
    xyz = np.array([0., {"left": .5, "right": -.5}[side] * separation_m, 0.])
    r = Rotation.identity()
    for (offset, angles), q in zip(_PIPER_CHAIN, vector(joints, 6), strict=True):
        xyz += r.apply(offset)
        r = r * Rotation.from_euler("xyz", angles) * Rotation.from_euler("z", q)
        yield xyz.copy(), r


def forward(side, joints, separation_m=RECORDED_SEPARATION_M):
    xyz, r = list(link_frames(side, joints, separation_m))[-1]
    return xyz + r.apply([0, 0, 0.14]), r


def diagnose(side, joints, target, rotation, separation_m=RECORDED_SEPARATION_M, *, retry=False, inspect_path=False):
    """Report residuals only. A small IK residual says nothing about path safety."""
    q = vector(joints, 6)
    lo, hi = PIPER_JOINT_LIMITS.T
    target = vector(target, 3)
    goal = Rotation.from_matrix(tcp_rotation(rotation))

    def residual(x):
        xyz, r = forward(side, x, separation_m)
        return np.r_[xyz - target, (goal.inv() * r).as_rotvec()]

    def solve(seed):
        return least_squares(residual, seed, bounds=(lo, hi), max_nfev=200)

    def solved(fit):
        return (fit.success and np.linalg.norm(fit.fun[:3]) <= .002
                and np.linalg.norm(fit.fun[3:]) <= np.deg2rad(1.))

    def change(fit):
        return float(np.rad2deg(np.max(np.abs(fit.x - q))))

    first = solve(np.clip(q, lo, hi))
    fits = [first]
    if retry and (not solved(first) or change(first) > 35):
        # Deterministic alternative seeds. Never change the requested orientation.
        for seed in ((lo+hi)/2, np.array([q[0], 1., -1., 0., -.7, 0.]),
                     np.array([q[0], 1.8, -1.8, 0., .7, 0.])):
            fits.append(solve(np.clip(seed, lo, hi)))
    valid = [f for f in fits if solved(f)]
    fit = min(valid, key=change) if valid else min(fits, key=lambda f: f.cost)
    jump = change(fit)
    extra = {}
    if inspect_path and solved(fit):
        start, initial = forward(side, q, separation_m)
        times = np.linspace(0., 1., max(2, int(np.ceil(jump/.5))+1))
        rotations = Slerp([0., 1.], Rotation.concatenate([initial, goal]))(times)
        errors = []
        for t, reference in zip(times, rotations, strict=True):
            x, r = forward(side, q+t*(fit.x-q), separation_m)
            errors.append([1000*np.linalg.norm(x-(start+t*(target-start))),
                           np.degrees((reference.inv()*r).magnitude()), 1000*(x[2]-TABLE_Z_M)])
        extra = dict(max_linear_reference_error_mm=float(np.max(errors, axis=0)[0]),
                     max_orientation_error_deg=float(np.max(errors, axis=0)[1]),
                     min_sampled_tcp_above_table_mm=float(np.min(errors, axis=0)[2]))
    return dict(**extra, max_joint_delta_deg=jump, converged=bool(fit.success),
                attempts=len(fits), initial_pose_solved=bool(solved(first)),
                near_limits=(np.flatnonzero(np.minimum(fit.x-lo, hi-fit.x) < 1e-5)+1).tolist(),
                outside_limits=(np.flatnonzero((q < lo) | (q > hi)) + 1).tolist(),
                fk_error_mm=float(np.linalg.norm(residual(q)[:3]) * 1000),
                fk_error_deg=float(np.rad2deg(np.linalg.norm(residual(q)[3:]))),
                ik_error_mm=float(np.linalg.norm(fit.fun[:3]) * 1000),
                ik_error_deg=float(np.rad2deg(np.linalg.norm(fit.fun[3:]))))


def reconcile(raw):
    """Recognize old flange recordings only when both position and rotation agree."""

    checks = {}
    for side in ("left", "right"):
        arm = raw[side]
        if "joints_rad" not in arm:
            checks[side] = {"reference": "assumed_tcp_no_joints"}
            continue
        q = arm["joints_rad"]
        xyz, r = forward(side, q)
        if "tcp_xyz_m" not in arm and "tcp_rotation" not in arm:
            # Keep the historical FK frame here. Frames.observe shifts both bases once.
            arm.update(tcp_xyz_m=xyz.tolist(), tcp_rotation=r.as_matrix().tolist())
            checks[side] = dict(reference="derived_from_joints",
                                outside_limits=(np.flatnonzero(
                                    (q < PIPER_JOINT_LIMITS[:, 0]) |
                                    (q > PIPER_JOINT_LIMITS[:, 1])) + 1).tolist())
            continue
        target = vector(arm["tcp_xyz_m"], 3)
        rotation = tcp_rotation(arm["tcp_rotation"])
        offset = r.inv().apply(xyz - target)
        if not np.allclose(rotation, r.as_matrix(), atol=1e-5):
            raise ValueError(f"{side} rotation disagrees with joint feedback")
        if np.linalg.norm(offset) < 1e-5:
            reference = "tcp"
        elif np.linalg.norm(offset - [0., 0., .14]) < 1e-5:
            reference = "legacy_link6"
            arm["tcp_xyz_m"] = xyz.tolist()
        else:
            raise ValueError(f"{side} unknown TCP offset {offset}")
        checks[side] = dict(reference=reference, offset_local_m=offset.tolist(),
                            **diagnose(side, q, arm["tcp_xyz_m"], rotation))
    return checks






