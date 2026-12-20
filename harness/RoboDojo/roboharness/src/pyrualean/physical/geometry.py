"""Explicit geometry on supplied estimates; no depth access or hidden object state."""

import numpy as np


def vector(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError("expected finite XYZ vector")
    return value


def relation(a, b, plane_normal=None, axis_a=None, axis_b=None):
    """Same-frame points, metres. Optional signed distance to plane through b."""
    delta = vector(b) - vector(a)
    result = {"delta_xyz": delta.tolist(), "distance_m": float(np.linalg.norm(delta))}
    if plane_normal is not None:
        normal = vector(plane_normal)
        if np.linalg.norm(normal) < 1e-9:
            raise ValueError("plane normal must be nonzero")
        result["signed_plane_distance_m"] = float(-delta @ normal / np.linalg.norm(normal))
    if (axis_a is None) != (axis_b is None):
        raise ValueError("provide both axes")
    if axis_a is not None:
        first, second = vector(axis_a), vector(axis_b)
        norm = np.linalg.norm(first) * np.linalg.norm(second)
        if norm < 1e-9:
            raise ValueError("axes must be nonzero")
        result["axis_angle_deg"] = float(
            np.degrees(np.arccos(np.clip(first @ second / norm, -1, 1)))
        )
    return result


def align_reference(source, target, tcp, offset=(0, 0, 0), axes=("x", "y", "z")):
    """Translation hypothesis compensating source/TCP offset; unchanged orientation."""
    if not axes or len(set(axes)) != len(axes) or any(a not in ("x", "y", "z") for a in axes):
        raise ValueError("axes must be distinct x/y/z")
    source, target, tcp, offset = map(vector, (source, target, tcp, offset))
    delta = np.where([a in axes for a in ("x", "y", "z")], target + offset - source, 0)
    return {
        "target_tcp_xyz": (tcp + delta).tolist(),
        "translation_xyz": delta.tolist(),
        "source_minus_tcp_xyz": (source - tcp).tolist(),
        "assumption": "source follows TCP rigidly without rotation; not verified attachment",
        "units": "metres",
        "frame": "world",
    }


def ray_plane(origin, direction, plane_point, plane_normal):
    """Ray/explicit-plane intersection; constructed geometry, not sensed depth."""
    origin, direction, point, normal = map(vector, (origin, direction, plane_point, plane_normal))
    norm = np.linalg.norm(direction) * np.linalg.norm(normal)
    denom = direction @ normal
    if norm < 1e-9 or abs(denom) / norm < 1e-6:
        raise ValueError("degenerate or parallel ray/plane")
    t = (point - origin) @ normal / denom
    if t < 0:
        raise ValueError("intersection behind ray origin")
    return {"xyz": (origin + t * direction).tolist(), "constructed": True}


def transform_point(point, matrix):
    """Explicit rigid 4x4 destination-from-source transform, translations in metres."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("expected finite 4x4 transform")
    r = matrix[:3, :3]
    if not np.allclose(matrix[3], [0, 0, 0, 1]) or not np.allclose(r.T @ r, np.eye(3), atol=1e-5):
        raise ValueError("expected rigid homogeneous transform")
    if not np.isclose(np.linalg.det(r), 1, atol=1e-5):
        raise ValueError("rotation must be right handed")
    return (r @ vector(point) + matrix[:3, 3]).tolist()
