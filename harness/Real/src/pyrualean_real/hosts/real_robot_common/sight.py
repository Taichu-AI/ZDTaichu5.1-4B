"""RGB observations, segmentation and world maps for real robots.

Cameras may supply RGB only.  ``segment`` says where in a recorded image an
object is and, when that step has a world map, where its mask stands in the
world; ``world_maps`` builds those maps by running Depth Anything 3 on the frame
and projecting with the measured calibration, or directly from a depth camera
when the observation carries that camera's measured depth.  The depth map
itself is an intermediate of that step: the host keeps it next to the frames
for inspection, but it is never handed out.  ``sample_world_xyz`` and
``query_world_map`` answer the pixel queries a policy makes against a map that
was already recorded.
"""

from __future__ import annotations

import os
from io import BytesIO
from typing import Any

import numpy as np


def decode_rgb(bridge: Any, message: Any) -> Any:
    """Decode a ROS image at native resolution as an RGB array."""
    image = bridge.imgmsg_to_cv2(message, desired_encoding="rgb8")
    if image is None or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("expected a nonempty H × W × 3 RGB image")
    return image


def depth_camera_name(key: str) -> str:
    """The RGB camera a ``*depth`` topic key (e.g. ``hand_right_depth``) belongs to."""

    return key[: -len("depth")].rstrip("_-")


_DEPTH_ENCODINGS = {
    "16uc1": ("u2", 0.001),
    "mono16": ("u2", 0.001),
    "32fc1": ("f4", 1.0),
}


def decode_depth_message(message: Any) -> np.ndarray:
    """Decode a depth ``sensor_msgs/Image`` into an HxW float64 map in metres.

    The 16-bit encodings (``16UC1`` / ``mono16``) carry ROS depth images in
    millimetres; ``32FC1`` already carries metres.  Pixels without a reading
    (zero, non-finite or non-positive) become NaN.
    """

    encoding = str(message.encoding).lower()
    spec = _DEPTH_ENCODINGS.get(encoding)
    if spec is None:
        raise ValueError(f"unsupported depth encoding: {message.encoding}")
    kind, scale = spec
    width, height = int(message.width), int(message.height)
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image size {width}x{height}")
    dtype = np.dtype((">" if getattr(message, "is_bigendian", 0) else "<") + kind)
    row_bytes = width * dtype.itemsize
    step = int(message.step) or row_bytes
    if step < row_bytes:
        raise ValueError(f"image row step {step} is smaller than {row_bytes} bytes")

    if isinstance(message.data, np.ndarray):
        buf = np.asarray(message.data, dtype=np.uint8).reshape(-1)
    else:
        buf = np.frombuffer(message.data, dtype=np.uint8)
    if buf.size < step * height:
        raise ValueError(
            f"depth buffer has {buf.size} bytes, expected at least {step * height}"
        )
    rows = buf[: step * height].reshape(height, step)
    raw = rows[:, :row_bytes].copy().view(dtype).reshape(height, width)
    depth = raw.astype(np.float64) * scale
    valid = np.isfinite(depth) & (depth > 0.0)
    return np.where(valid, depth, np.nan)


def png_bytes(image: Any) -> bytes:
    """Encode an RGB observation for ``image()`` / ``show()``."""
    from PIL import Image

    output = BytesIO()
    Image.fromarray(image).save(output, format="PNG")
    return output.getvalue()


def read_png(data: bytes) -> Any:
    """Decode a recorded frame back into an RGB uint8 array."""
    from PIL import Image

    with Image.open(BytesIO(data)) as image:
        return np.asarray(image.convert("RGB"))


def overlay(rgb: Any, mask: Any, colour: tuple[int, int, int] = (255, 0, 0)) -> Any:
    """The frame with the mask tinted half-way towards ``colour``.

    This is what ``segment`` saves as its overlay artifact: the picture a policy
    loads to check that the mask really is the object it named.
    """

    image = np.array(rgb, dtype=np.uint8, copy=True)
    mask = np.asarray(mask, dtype=bool)
    tint = np.asarray(colour, dtype=np.float32)
    image[mask] = (0.5 * image[mask].astype(np.float32) + 0.5 * tint).astype(np.uint8)
    return image


def _mask_world_xyz(
    mask: np.ndarray, world: Any, world_error: str | None
) -> tuple[list[float] | None, str | None]:
    """The median finite world point under ``mask``, or ``(None, why there is none)``."""

    if world is None:
        return None, world_error or "no world map was recorded for this step"
    world = np.asarray(world)
    if world.shape[:2] != mask.shape:
        return None, f"the world map {world.shape[:2]} does not match the image {mask.shape}"
    points = world[mask]
    finite = np.isfinite(points).all(axis=-1)
    if not finite.any():
        return None, "the mask covers no pixel with a finite world point"
    return [float(value) for value in np.median(points[finite], axis=0)], None


def segment(
    sam3: Any,
    rgb: Any,
    *,
    prompt: str | None = None,
    point: Any = None,
    camera: str | None = None,
    min_score: float = 0.2,
    step: int = -1,
    world: Any | None = None,
    world_error: str | None = None,
) -> dict[str, Any]:
    """Locate an object in one recorded RGB frame (SAM3) and place its mask in the world.

    Give exactly one of ``prompt`` (a short visual description) and ``point`` (a
    ``[row, col]`` pixel of this frame).  ``sam3`` is a ``LocalSam3`` / ``Sam3Http``
    client, or None when the session was booted without one.  The answer carries
    ``found``, ``score``, ``box``, ``camera``, ``step``, ``world_xyz``, ``error`` /
    ``world_error`` plus ``mask``, the boolean mask the host paints into the
    overlay artifact and never hands to the policy.

    ``world`` is the per-pixel world map recorded at the same step, or None when
    that step has none: ``world_xyz`` is then None and ``world_error`` says why.
    Nothing here reads a camera or moves the robot.
    """

    if prompt is not None and (not isinstance(prompt, str) or not prompt.strip()):
        return {"error": "prompt must be a non-empty string"}
    if (prompt is not None) == (point is not None):
        return {"error": "give exactly one of prompt or point"}
    pixel = None
    if point is not None:
        try:
            pixel = [int(point[0]), int(point[1])]
        except (IndexError, TypeError, ValueError):
            return {"error": f"point must be a [row, col] pixel, got {point!r}"}
    if sam3 is None:
        return {"error": "SAM3 segmentation is unavailable"}
    try:
        res = sam3.segment(rgb, text_prompt=prompt, point=pixel, min_score=float(min_score))
    except (TypeError, ValueError) as exc:
        return {"error": str(exc)}
    base = {"camera": camera, "step": int(step)}
    score = None if res.score is None else float(res.score)
    box = None if res.box is None else [float(value) for value in res.box]
    if not res.found:
        return {
            **base,
            "found": False,
            "score": score,
            "box": box,
            "world_xyz": None,
            "error": res.reason or "SAM3 found no mask",
        }
    mask = np.asarray(res.mask, dtype=bool)
    xyz, why = _mask_world_xyz(mask, world, world_error)
    return {
        **base,
        "found": True,
        "score": score,
        "box": box,
        "world_xyz": xyz,
        "error": None,
        "world_error": why,
        "mask": mask,
    }


def _frame_shape(image: Any) -> tuple[int, int]:
    """Rows and columns of an RGB frame given as an array or an image file."""

    if isinstance(image, (str, os.PathLike)):
        from PIL import Image

        with Image.open(image) as opened:
            cols, rows = opened.size
        return int(rows), int(cols)
    array = np.asarray(image)
    if array.ndim < 2:
        raise ValueError(f"expected an H × W image, got shape {array.shape}")
    return int(array.shape[0]), int(array.shape[1])


def world_maps(
    rgb: dict[str, Any],
    depth_client: Any,
    calibration: Any,
    tcp_poses: dict[str, Any] | None = None,
    *,
    depths: dict[str, Any] | None = None,
    sensor_depths: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Per-pixel world XYZ of every recorded camera, in the shared world frame.

    ``rgb`` maps a camera to its frame, as an RGB array or as the path of an
    image file; ``depth_client`` answers ``depth(image) -> (H, W)`` metres for
    either form (see :mod:`.da3_local` and :mod:`.da3_http`) and ``calibration``
    is the measured camera geometry (:mod:`.real_robot_cali`).  ``tcp_poses``
    maps each moving parent frame name to the 4x4 world-frame pose of the same
    observation, which cameras mounted on an arm need.  Cameras the calibration
    does not describe are skipped; a camera without a usable depth map raises,
    so a partial answer is never mistaken for a complete one.

    ``sensor_depths``, when given, maps a camera to a metric depth map measured
    by a depth camera (metres, pixel aligned with the recorded RGB frame): that
    camera is projected straight from it and ``depth_client`` is never called
    for it.  A measured depth map needs a pinhole calibration, because a fisheye
    RGB frame is rectified when it is recorded while the depth map is not.

    ``depths``, when given, is filled with the per-camera depth map the world maps
    were projected from, so a caller that keeps the maps can keep that
    intermediate next to them; it never becomes part of the answer.
    """

    if depth_client is None and not sensor_depths:
        raise ValueError("no usable depth source is available")
    if calibration is None:
        raise ValueError("no camera calibration is available")
    maps: dict[str, Any] = {}
    for camera, image in rgb.items():
        if not calibration.has(camera):
            continue
        if sensor_depths and camera in sensor_depths:
            entry = calibration.camera(camera)
            if entry.model != "pinhole":
                raise ValueError(
                    f"camera {camera!r} is {entry.model}: its RGB frame is rectified "
                    "when recorded, so a measured depth map is not aligned with it"
                )
            depth = np.asarray(sensor_depths[camera], dtype=np.float64)
            if depth.ndim != 2:
                raise ValueError(
                    f"measured depth of camera {camera!r} must be (H, W), got {depth.shape}"
                )
            shape = _frame_shape(image)
            if depth.shape != shape:
                raise ValueError(
                    f"measured depth of camera {camera!r} is {depth.shape}, "
                    f"not pixel aligned with its RGB frame {shape}"
                )
        else:
            if depth_client is None:
                raise ValueError(
                    f"no usable depth source is available for camera {camera!r}"
                )
            depth = depth_client.depth(image)
        maps[camera] = calibration.world_map(depth, camera, tcp_poses)
        if depths is not None:
            depths[camera] = depth
    return maps


def world_error(code: str, message: str, **details: Any) -> dict[str, Any]:
    """The payload a world-map query answers with when it cannot be answered.

    Shape ``{"success": False, "error": {...}}``, which robot classes turn
    into a ``ToolError`` carrying the code.
    """

    return {"success": False, "error": {"code": code, "message": message, **details}}


def _world_map(world: Any) -> np.ndarray:
    array = np.asarray(world)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"world map must be (H, W, 3), got shape {array.shape}")
    return array


def _base(world: np.ndarray, view: str, step: int) -> dict[str, Any]:
    """The fields every successful world-map answer carries."""

    rows, cols = world.shape[:2]
    return {
        "success": True,
        "step_idx": int(step),
        "view": view,
        "coordinate_space": view,
        "image_shape": [int(rows), int(cols)],
        "pixel_order": "row_col",
        "coordinate_order": "xyz",
        "frame": "world",
        "unit": "metre",
    }


def sample_world_xyz(
    world: Any,
    view: str,
    pixels: Any,
    *,
    step: int,
    neighborhood: int = 1,
) -> dict[str, Any]:
    """World XYZ under each requested pixel of a recorded ``world`` map.

    ``pixels`` are ``[row, col]`` pairs in the pixel space of ``view``; each
    answer is the per-axis median of the finite points in the square window of
    half-size ``neighborhood`` around it.  A pixel outside the map, or a window
    without a single finite point, is an error payload: a partial answer is
    never mistaken for a complete one.
    """

    world = _world_map(world)
    rows, cols = world.shape[:2]
    half = int(neighborhood)
    samples: list[dict[str, Any]] = []
    for pixel in pixels:
        row, col = int(pixel[0]), int(pixel[1])
        if not (0 <= row < rows and 0 <= col < cols):
            return world_error(
                "pixel_out_of_bounds",
                "The pixel is outside this view's world map.",
                pixel=[row, col],
                shape=[rows, cols],
                valid_row_range=[0, rows - 1],
                valid_col_range=[0, cols - 1],
            )
        box = (slice(max(0, row - half), row + half + 1), slice(max(0, col - half), col + half + 1))
        window = world[box]
        finite = np.isfinite(window)
        mask = finite.all(axis=-1)
        count = int(np.count_nonzero(mask))
        if not count:
            return world_error(
                "no_valid_points",
                "No finite world point in the pixel's neighbourhood.",
                pixel=[row, col],
                neighborhood=half,
            )
        samples.append(
            {
                "pixel": [row, col],
                "valid": True,
                "xyz": [float(value) for value in np.median(window[mask], axis=0)],
                "valid_points": count,
                "valid_coordinates": [int(value) for value in finite.sum(axis=(0, 1))],
            }
        )
    return {**_base(world, view, step), "neighborhood": half, "samples": samples}


def query_world_map(
    world: Any,
    view: str,
    bbox: Any,
    *,
    step: int,
    max_points: int = 256,
) -> dict[str, Any]:
    """Statistics of the world points inside a half-open pixel box of ``world``.

    ``bbox`` is ``[row_start, col_start, row_end, col_end]``; the answer reports
    the per-axis extremes and median of the finite points, how many pixels had
    one, and up to ``max_points`` ``(pixel, xyz)`` samples spread over the box
    in row-major order.  A box outside the map, or one without a single finite
    point, is an error payload.
    """

    world = _world_map(world)
    rows, cols = world.shape[:2]
    row_start, col_start, row_end, col_end = (int(value) for value in bbox)
    if not (0 <= row_start < row_end <= rows and 0 <= col_start < col_end <= cols):
        return world_error(
            "bbox_out_of_bounds",
            "bbox must be inside the view",
            bbox=[row_start, col_start, row_end, col_end],
            shape=[rows, cols],
            valid_row_range=[0, rows],
            valid_col_range=[0, cols],
        )
    region = world[row_start:row_end, col_start:col_end]
    mask = np.isfinite(region).all(axis=-1)
    count = int(np.count_nonzero(mask))
    if not count:
        return world_error(
            "no_valid_points",
            "No finite world point inside the bbox.",
            bbox=[row_start, col_start, row_end, col_end],
        )
    points = region[mask]  # row-major, like np.argwhere
    index = np.argwhere(mask)
    limit = int(max_points)
    chosen = slice(0, count, max(1, count // limit))
    sampled_points = points[chosen][:limit]
    sampled_index = index[chosen][:limit]
    return {
        **_base(world, view, step),
        "bbox": [row_start, col_start, row_end, col_end],
        "bbox_interval": "half_open",
        "valid_points": count,
        "returned_points": int(len(sampled_points)),
        "xyz_min": [float(value) for value in points.min(axis=0)],
        "xyz_max": [float(value) for value in points.max(axis=0)],
        "xyz_median": [float(value) for value in np.median(points, axis=0)],
        "points": [
            {"pixel": [row_start + int(i), col_start + int(j)], "xyz": [float(v) for v in xyz]}
            for (i, j), xyz in zip(sampled_index, sampled_points, strict=True)
        ],
    }
