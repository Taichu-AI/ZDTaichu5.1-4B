"""Camera calibration and pixel-to-world projection for real robots.

Cameras may supply RGB only: a pixel becomes a world point once a depth map
says how far the surface behind it is (see :mod:`.da3_local`).  This module owns
the measured camera geometry:

* ``fx / fy / cx / cy`` -- the pinhole intrinsics of the recorded RGB frame;
* ``mount`` -- the 4x4 pose of the camera in its parent frame, with the optical
  convention x right, y down, z forward.

The parent frame of each camera is part of the calibration: it may be the
shared world frame itself or a moving frame such as an arm TCP, in which case
its pixels reach the world through the parent pose measured at the same
observation.

Nothing here is predicted by a model: Depth Anything 3's own camera estimates
are deliberately ignored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np

#: Image size the calibration was measured at, when the file leaves it out.
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480

#: Coefficients of the equidistant fisheye model, in the order the file stores them.
FISHEYE_ORDER = ("k1", "k2", "k3", "k4")


def _camera_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    return np.array(
        [[float(fx), 0.0, float(cx)], [0.0, float(fy), float(cy)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "fisheye undistortion needs OpenCV (pip install opencv-python)"
        ) from exc
    return cv2


@lru_cache(maxsize=16)
def _fisheye_maps(
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    distortion: tuple[float, ...],
    new_fx: float,
    new_fy: float,
    new_cx: float,
    new_cy: float,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV remap tables of one fisheye-to-pinhole mapping, built once and reused."""

    cv2 = _cv2()
    return cv2.fisheye.initUndistortRectifyMap(
        _camera_matrix(fx, fy, cx, cy),
        np.asarray(distortion, dtype=np.float64),
        np.eye(3),
        _camera_matrix(new_fx, new_fy, new_cx, new_cy),
        (width, height),
        cv2.CV_16SC2,
    )


def undistort_fisheye(
    image: Any,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    distortion: tuple[float, ...] | list[float],
    *,
    new_fx: float | None = None,
    new_fy: float | None = None,
    new_cx: float | None = None,
    new_cy: float | None = None,
) -> np.ndarray:
    """Remove equidistant fisheye distortion into a pinhole view with remap tables.

    Every output pixel of the output camera matrix (``new_fx/new_fy/new_cx/
    new_cy``, defaulting to the calibrated K) is mapped through the inverse
    equidistant model ``theta_d = theta (1 + k1 theta^2 + k2 theta^4 +
    k3 theta^6 + k4 theta^8)`` to its source pixel by
    ``cv2.fisheye.initUndistortRectifyMap``; the tables are cached, so a frame
    stream only looks them up.  Sampling is bilinear.  Smaller output focal
    lengths widen the field of view.  Pixels whose source falls outside the
    frame become black.
    """

    array = np.asarray(image)
    if array.ndim not in (2, 3):
        raise ValueError(f"image must be 2-D or 3-D, got shape {array.shape}")
    rows, cols = array.shape[:2]
    map1, map2 = _fisheye_maps(
        float(fx),
        float(fy),
        float(cx),
        float(cy),
        tuple(float(value) for value in distortion),
        float(fx if new_fx is None else new_fx),
        float(fy if new_fy is None else new_fy),
        float(cx if new_cx is None else new_cx),
        float(cy if new_cy is None else new_cy),
        int(cols),
        int(rows),
    )
    cv2 = _cv2()
    return cv2.remap(
        array, map1, map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )


def _number(value: Any, what: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what} must be a number, got {value!r}") from exc
    if not isfinite(number):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return number


def _vector(value: Any, length: int, what: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{what} needs {length} numbers, got {value!r}")
    return tuple(_number(item, what) for item in value)


def _new_camera_matrix(value: Any, name: str, path: Path) -> np.ndarray:
    """Parse the 3x3 output pinhole matrix ``new_K`` of a fisheye camera."""

    what = f"{path}: camera {name!r} new_K"
    if value is None:
        raise ValueError(f"{what} is required for a fisheye camera")
    if (
        isinstance(value, (list, tuple))
        and len(value) == 3
        and all(isinstance(row, (list, tuple)) and len(row) == 3 for row in value)
    ):
        rows = [_vector(row, 3, what) for row in value]
    elif isinstance(value, (list, tuple)):
        flat = _vector(value, 9, what)
        rows = [flat[0:3], flat[3:6], flat[6:9]]
    else:
        raise ValueError(f"{what} must be a 3x3 matrix, got {value!r}")
    matrix = np.asarray(rows, dtype=np.float64)
    if matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
        raise ValueError(f"{what} needs positive focal lengths")
    if not (
        np.isclose(matrix[0, 1], 0.0)
        and np.isclose(matrix[1, 0], 0.0)
        and np.allclose(matrix[2], [0.0, 0.0, 1.0])
    ):
        raise ValueError(f"{what} must be [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]")
    return matrix


@dataclass(frozen=True)
class Camera:
    """One calibrated RGB camera: pinhole intrinsics plus a pose in its parent frame."""

    name: str
    parent: str
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    #: 4x4, camera (x right, y down, z forward) -> parent frame; columns are the
    #: camera axes in the parent frame, the last column is the camera position.
    mount: np.ndarray
    #: Lens model: ``pinhole`` (no distortion) or ``fisheye`` (equidistant).
    model: str = "pinhole"
    #: Fisheye coefficients ordered k1..k4; empty for a pinhole camera.
    distortion: tuple[float, ...] = ()
    #: Output pinhole K of the rectified frame, 3x3 at the calibrated image
    #: size; ``None`` for a pinhole camera.
    new_k: np.ndarray | None = None

    def _source_intrinsics(self, shape: tuple[int, int]) -> tuple[float, float, float, float]:
        """The calibrated K resized to an image of ``shape`` = (rows, cols) pixels."""

        rows, cols = int(shape[0]), int(shape[1])
        if rows <= 0 or cols <= 0:
            raise ValueError(f"image shape {shape!r} has no pixels")
        if (rows, cols) == (self.height, self.width):
            return self.fx, self.fy, self.cx, self.cy
        scale_x, scale_y = cols / self.width, rows / self.height
        return self.fx * scale_x, self.fy * scale_y, self.cx * scale_x, self.cy * scale_y

    def intrinsics(self, shape: tuple[int, int]) -> tuple[float, float, float, float]:
        """``(fx, fy, cx, cy)`` of the recorded (rectified) image of ``shape``.

        A pinhole camera keeps its calibrated K.  A fisheye camera reports its
        ``new_K``, the output pinhole matrix the frame is undistorted onto,
        resized to ``shape`` like the calibrated K.
        """

        fx, fy, cx, cy = self._source_intrinsics(shape)
        if self.model != "fisheye":
            return fx, fy, cx, cy
        if self.new_k is None:  # pragma: no cover - rejected when loading
            raise ValueError(f"camera {self.name!r} is fisheye but has no new_K")
        rows, cols = int(shape[0]), int(shape[1])
        scale_x, scale_y = cols / self.width, rows / self.height
        return (
            float(self.new_k[0, 0]) * scale_x,
            float(self.new_k[1, 1]) * scale_y,
            float(self.new_k[0, 2]) * scale_x,
            float(self.new_k[1, 2]) * scale_y,
        )

    def undistort(self, image: Any) -> np.ndarray:
        """Rectify one captured RGB frame into a pinhole view using this calibration.

        A pinhole camera returns the frame untouched.  A fisheye camera is
        remapped with cached OpenCV remap tables from its calibrated K/D onto
        the output pinhole matrix reported by :meth:`intrinsics`, so rectified
        pixels keep the reported intrinsics and the depth map of the rectified
        frame projects with them directly.
        """

        array = np.asarray(image)
        if self.model == "pinhole":
            return array
        src_fx, src_fy, src_cx, src_cy = self._source_intrinsics(array.shape[:2])
        fx, fy, cx, cy = self.intrinsics(array.shape[:2])
        return undistort_fisheye(
            array,
            src_fx,
            src_fy,
            src_cx,
            src_cy,
            self.distortion,
            new_fx=fx,
            new_fy=fy,
            new_cx=cx,
            new_cy=cy,
        )

    def points(self, depth: Any) -> np.ndarray:
        """Camera-frame points ``(H, W, 3)`` in metres of the surface each pixel sees.

        ``depth`` is the metric depth along the optical axis, pixel aligned with
        the RGB frame.  Pixels without a usable depth (non-finite or not
        positive) are NaN.
        """

        depth = np.asarray(depth, dtype=np.float64)
        if depth.ndim != 2:
            raise ValueError(f"depth must be a 2-D (H, W) map, got shape {depth.shape}")
        rows, cols = depth.shape
        fx, fy, cx, cy = self.intrinsics((rows, cols))
        valid = np.isfinite(depth) & (depth > 0.0)
        metres = np.where(valid, depth, 0.0)
        points = np.empty((rows, cols, 3), dtype=np.float64)
        points[..., 0] = metres * ((np.arange(cols) - cx) / fx)[None, :]
        points[..., 1] = metres * ((np.arange(rows) - cy) / fy)[:, None]
        points[..., 2] = metres
        points[~valid] = np.nan
        return points

    def parent_points(self, depth: Any) -> np.ndarray:
        """The same points expressed in the camera's parent frame."""

        points = self.points(depth)
        return points @ self.mount[:3, :3].T + self.mount[:3, 3]


@dataclass(frozen=True)
class Calibration:
    """The measured camera geometry of one robot, as read from a YAML file."""

    cameras: dict[str, Camera]
    up: tuple[float, ...] | None = None
    forward: tuple[float, ...] | None = None
    #: Robot-specific measurements kept alongside the camera geometry (further
    #: top-level keys of the calibration file).
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        cameras: Any = None,
        parents: dict[str, str] | None = None,
    ) -> Calibration:
        """Read a calibration file; a malformed file raises ``ValueError``.

        ``cameras`` optionally restricts the accepted camera names.  The parent
        frame of a camera is read from its ``parent`` entry when present, from
        ``parents`` otherwise, and defaults to ``"world"``.  PyYAML is imported
        here, not at module import: a run without world maps never needs it.
        """

        path = Path(path)
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise RuntimeError(
                "reading the calibration file needs PyYAML (pip install pyyaml)"
            ) from exc
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ValueError(f"cannot read calibration {path}: {exc}") from exc
        except yaml.YAMLError as exc:
            raise ValueError(f"cannot parse calibration {path}: {exc}") from exc
        if isinstance(data, dict) and "calibration" in data:
            data = data["calibration"]
        return cls.from_mapping(data, cameras=cameras, parents=parents, source=path)

    @classmethod
    def from_mapping(cls, data, *, cameras=None, parents=None, source="calibration"):
        """Parse the calibration section embedded in a robot configuration."""
        path = source
        if not isinstance(data, dict):
            raise ValueError(f"{path}: calibration needs a mapping with a 'cameras' key")
        entries = data.get("cameras")
        if not isinstance(entries, dict) or not entries:
            raise ValueError(f"{path}: 'cameras' needs one entry per calibrated camera")
        if cameras is not None:
            allowed = tuple(cameras)
            unknown = sorted(set(entries) - set(allowed))
            if unknown:
                raise ValueError(
                    f"{path}: unknown camera name(s) {unknown}; expected {list(allowed)}"
                )
        parsed = {
            name: _camera(name, entry, path, _parent(name, entry, parents))
            for name, entry in entries.items()
        }
        metadata = {
            key: value for key, value in data.items() if key not in ("cameras", "up", "forward")
        }
        return cls(
            cameras=parsed,
            up=_optional_vector(data.get("up"), 3, "up"),
            forward=_optional_vector(data.get("forward"), 3, "forward"),
            metadata=metadata,
        )

    def has(self, camera: str) -> bool:
        """Whether ``camera`` was calibrated in this file."""

        return camera in self.cameras

    def undistort(self, camera: str, image: Any) -> np.ndarray:
        """Rectify one frame with the named camera's lens calibration, if any."""

        entry = self.cameras.get(camera)
        return np.asarray(image) if entry is None else entry.undistort(image)

    def camera(self, camera: str) -> Camera:
        """The calibration of ``camera``; an uncalibrated name raises ``ValueError``."""

        try:
            return self.cameras[camera]
        except KeyError as exc:
            raise ValueError(
                f"camera {camera!r} is not calibrated; known: {sorted(self.cameras)}"
            ) from exc

    def world_map(
        self, depth: Any, camera: str, tcp_poses: dict[str, Any] | None = None
    ) -> np.ndarray:
        """World XYZ ``(H, W, 3)`` in metres for every pixel of ``depth``.

        ``tcp_poses`` maps each moving parent frame name to the 4x4 world-frame
        pose measured at the same observation; a camera whose parent is
        ``"world"`` needs none.  Pixels without depth are NaN.
        """

        entry = self.camera(camera)
        points = entry.parent_points(depth)
        if entry.parent == "world":
            return points.astype(np.float32)
        pose = (tcp_poses or {}).get(entry.parent)
        if pose is None:
            raise ValueError(
                f"camera {camera!r} is mounted on the {entry.parent} frame: "
                "its world-frame pose is required to place its pixels"
            )
        pose = np.asarray(pose, dtype=np.float64)
        if pose.shape != (4, 4):
            raise ValueError(f"the {entry.parent} pose must be 4x4, got {pose.shape}")
        return (points @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)


def _optional_vector(value: Any, length: int, what: str) -> tuple[float, ...] | None:
    return None if value is None else _vector(value, length, what)


def _parent(name: str, entry: Any, parents: dict[str, str] | None) -> str:
    parent: Any = None
    if isinstance(entry, dict) and "parent" in entry:
        parent = entry["parent"]
    elif parents is not None:
        parent = parents.get(name, "world")
    else:
        parent = "world"
    if not isinstance(parent, str) or not parent:
        raise ValueError(f"camera {name!r} parent must be a non-empty frame name")
    return parent


def _camera(name: str, entry: Any, path: Path, parent: str) -> Camera:
    if not isinstance(entry, dict):
        raise ValueError(f"{path}: camera {name!r} needs a mapping of intrinsics and mount")
    values = {}
    for key in ("fx", "fy", "cx", "cy"):
        if key not in entry:
            raise ValueError(f"{path}: camera {name!r} is missing '{key}'")
        values[key] = _number(entry[key], f"{path}: camera {name!r} {key}")
    if values["fx"] <= 0 or values["fy"] <= 0:
        raise ValueError(f"{path}: camera {name!r} focal lengths must be positive")
    width = int(_number(entry.get("width", DEFAULT_WIDTH), f"{path}: camera {name!r} width"))
    height = int(_number(entry.get("height", DEFAULT_HEIGHT), f"{path}: camera {name!r} height"))
    if width <= 0 or height <= 0:
        raise ValueError(f"{path}: camera {name!r} needs a positive image size")
    default_mount = np.eye(4).reshape(-1).tolist()
    mount = np.asarray(
        _vector(entry.get("mount", default_mount), 16, f"{path}: camera {name!r} mount"),
        dtype=np.float64,
    ).reshape(4, 4)
    model = str(entry.get("model", entry.get("distortion_model", "pinhole"))).lower()
    if model in ("equidistant", "fisheye"):
        model = "fisheye"
    distortion: tuple[float, ...] = ()
    new_k: np.ndarray | None = None
    if model == "fisheye":
        raw = entry.get("D", entry.get("distortion"))
        if raw is None:
            raise ValueError(f"{path}: camera {name!r} is a fisheye camera but has no 'D'")
        coeffs = _vector(raw, 4, f"{path}: camera {name!r} D")
        order = entry.get("D_order", list(FISHEYE_ORDER))
        if not isinstance(order, (list, tuple)) or sorted(map(str, order)) != sorted(
            FISHEYE_ORDER
        ):
            raise ValueError(
                f"{path}: camera {name!r} D_order must be a permutation of {list(FISHEYE_ORDER)}"
            )
        names = [str(item) for item in order]
        distortion = tuple(coeffs[names.index(key)] for key in FISHEYE_ORDER)
        new_k = _new_camera_matrix(entry.get("new_K"), name, path)
    elif model != "pinhole":
        raise ValueError(
            f"{path}: camera {name!r} model must be 'pinhole' or 'fisheye', got {model!r}"
        )
    return Camera(
        name=name,
        parent=parent,
        fx=values["fx"],
        fy=values["fy"],
        cx=values["cx"],
        cy=values["cy"],
        width=width,
        height=height,
        mount=mount,
        model=model,
        distortion=distortion,
        new_k=new_k,
    )


__all__ = ["Calibration", "Camera", "DEFAULT_HEIGHT", "DEFAULT_WIDTH"]
