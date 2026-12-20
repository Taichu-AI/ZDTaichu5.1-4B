"""Point selection, pinned CoTracker3 inference, and image-plane motion evidence."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def rgb_frames(frames):
    array = np.asarray(frames)
    if array.ndim != 4 or array.shape[-1] != 3 or array.dtype != np.uint8:
        raise ValueError("frames must be uint8 RGB [T,H,W,3]")
    if not 2 <= len(array) <= 32 or min(array.shape[1:3]) < 16:
        raise ValueError("provide 2..32 frames, with H/W >= 16")
    return array


def select_points(image, mask=None, max_points=32, min_distance=5):
    """Shi-Tomasi corners inside an optional mask; returns row/column coordinates."""
    import cv2

    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("image must be uint8 RGB [H,W,3]")
    if not 1 <= max_points <= 256 or min_distance < 1:
        raise ValueError("max_points must be 1..256 and min_distance >= 1")
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != image.shape[:2]:
            raise ValueError("mask/image shape mismatch")
        # Avoid selecting a foreground/background boundary as an object feature.
        mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) * 255
    points = cv2.goodFeaturesToTrack(
        cv2.cvtColor(image, cv2.COLOR_RGB2GRAY),
        maxCorners=max_points,
        qualityLevel=0.01,
        minDistance=min_distance,
        mask=mask,
    )
    rc = [] if points is None else points[:, 0, ::-1].tolist()
    return {
        "points_rc": rc,
        "valid": bool(rc),
        "count": len(rc),
        "method": "Shi-Tomasi",
        "reason": None if rc else "no textured points",
    }


class CoTrackerBackend:
    """Explicit local source/weights. A subprocess isolates model imports and devices."""

    def __init__(self, config=None):
        path = Path(
            os.environ.get(
                "ROBOHARNESS_PERCEPTION_CONFIG",
                str(Path(__file__).resolve().parents[3] / "configs/physical-perception.local.json"),
            )
        )
        self.config = (
            dict(config)
            if config is not None
            else (json.loads(path.read_text()) if path.is_file() else {})
        )
        self._verified = None

    def availability(self):
        keys = ("source", "checkpoint", "python", "source_revision", "checkpoint_sha256")
        configured = all(self.config.get(k) for k in keys)
        files = configured and all(
            Path(self.config[k]).exists() for k in ("source", "checkpoint", "python")
        )
        return {
            "backend": "cotracker3_offline",
            "configured": bool(configured),
            "assets_present": bool(files),
            "device": self.config.get("device", "cpu"),
            "validated_on_call": True,
        }

    def _verify(self):
        if not self.availability()["assets_present"]:
            raise RuntimeError(
                "CoTracker3 assets/config missing; see physical-perception.example.json"
            )
        cfg = self.config
        checkpoint = Path(cfg["checkpoint"])
        stat = checkpoint.stat()
        revision = subprocess.check_output(
            ["git", "-C", cfg["source"], "rev-parse", "HEAD"],
            text=True,
            timeout=10,
        ).strip()
        if revision != cfg["source_revision"]:
            raise RuntimeError("CoTracker source revision mismatch")
        dirty = subprocess.check_output(
            ["git", "-C", cfg["source"], "status", "--porcelain", "--untracked-files=no"],
            text=True,
            timeout=10,
        )
        if dirty:
            raise RuntimeError("CoTracker source has modified tracked files")
        signature = (str(checkpoint), stat.st_size, stat.st_mtime_ns, cfg["checkpoint_sha256"])
        if self._verified != signature:
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != cfg["checkpoint_sha256"]:
                raise RuntimeError("CoTracker checkpoint hash mismatch")
            self._verified = signature

    def track(self, frames, points_rc):
        frames = rgb_frames(frames)
        points = np.asarray(points_rc, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 2 or not 1 <= len(points) <= 256:
            raise ValueError("points_rc must be [N,2], N in 1..256")
        h, w = frames.shape[1:3]
        if not np.isfinite(points).all() or (points < 0).any() or (points >= [h, w]).any():
            raise ValueError("query points must be finite and inside the first image")
        self._verify()
        cfg = self.config
        with tempfile.TemporaryDirectory(prefix="roboharness-tracks-") as tmp:
            root = Path(tmp)
            np.savez(root / "input.npz", frames=frames, points_rc=points)
            command = [
                cfg["python"],
                str(Path(__file__).with_name("tracking_worker.py")),
                "--source",
                cfg["source"],
                "--checkpoint",
                cfg["checkpoint"],
                "--input",
                str(root / "input.npz"),
                "--output",
                str(root / "output.npz"),
                "--device",
                cfg.get("device", "cpu"),
                "--threads",
                str(cfg.get("threads", 4)),
            ]
            env = dict(os.environ)
            if cfg.get("device", "cpu") == "cpu":
                env["CUDA_VISIBLE_DEVICES"] = ""
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                env=env,
                timeout=float(cfg.get("timeout_s", 180)),
            )
            if result.returncode:
                raise RuntimeError("CoTracker inference failed: " + result.stderr[-3000:])
            with np.load(root / "output.npz", allow_pickle=False) as data:
                rc = data["tracks_rc"].copy()
                visible = data["visible"].astype(bool)
        if rc.shape != (len(frames), len(points), 2) or visible.shape != rc.shape[:2]:
            raise RuntimeError("invalid tracker output shape")
        finite = np.isfinite(rc).all(axis=-1)
        inside = finite & (rc >= 0).all(axis=-1) & (rc < [h, w]).all(axis=-1)
        usable = visible & inside
        return {
            "backend": "cotracker3_offline",
            "source_revision": cfg["source_revision"],
            "checkpoint_sha256": cfg["checkpoint_sha256"],
            "coordinate_order": "row,col",
            "tracks_rc": np.where(np.isfinite(rc), rc, 0).tolist(),
            "visible": visible.tolist(),
            "usable": usable.tolist(),
            "usable_fraction": usable.mean(axis=1).tolist(),
            "valid": bool(usable[-1].any()),
            "image_shape": [h, w],
            "query_frame": 0,
            "limitations": [
                "2D image-plane tracks, not metric 3D motion",
                "visibility is model-estimated, not calibrated confidence",
                "query points must be visible and correctly identified in frame 0",
                "occlusion, drift, sparse frames and moving cameras can mislead",
            ],
        }


def relative_motion(tracks, object_indices, reference_indices, min_points=3):
    """Compare paired per-point displacements, never infer grasp/contact automatically.

    Reference may be gripper or background points selected by the agent. Outputs
    row/column pixels, not world coordinates. Translation subtraction does not
    compensate general camera rotation, depth-dependent parallax or deformation.
    """
    rc = np.asarray(tracks["tracks_rc"], dtype=float)
    usable = np.asarray(tracks["usable"], dtype=bool)
    if rc.ndim != 3 or rc.shape[-1] != 2 or usable.shape != rc.shape[:2]:
        raise ValueError("invalid track dimensions")
    if len(rc) < 2 or min_points < 1:
        raise ValueError("need >=2 frames and positive min_points")
    groups = [list(object_indices), list(reference_indices)]
    for ids in groups:
        if (
            not ids
            or len(set(ids)) != len(ids)
            or any(not isinstance(i, (int, np.integer)) or i < 0 or i >= rc.shape[1] for i in ids)
        ):
            raise ValueError("point indices must be unique and in range")
    if set(groups[0]) & set(groups[1]):
        raise ValueError("object and reference groups must not overlap")
    rows = []
    for t in range(len(rc)):
        values = []
        for ids in groups:
            ids = np.asarray(ids)
            good = usable[0, ids] & usable[t, ids]
            delta = rc[t, ids[good]] - rc[0, ids[good]]
            delta = delta[np.isfinite(delta).all(axis=1)]
            enough = len(delta) >= min_points
            center = np.median(delta, axis=0) if enough else None
            values.append(
                {
                    "count": len(delta),
                    "displacement_rc_px": center.tolist() if enough else None,
                    "median_residual_px": float(np.median(np.linalg.norm(delta - center, axis=1)))
                    if enough
                    else None,
                }
            )
        valid = all(v["displacement_rc_px"] is not None for v in values)
        relative = (
            (np.asarray(values[0]["displacement_rc_px"]) - values[1]["displacement_rc_px"]).tolist()
            if valid
            else None
        )
        rows.append(
            {
                "valid": valid,
                "object": values[0],
                "reference": values[1],
                "relative_displacement_rc_px": relative,
            }
        )
    return {
        "valid": rows[-1]["valid"],
        "frames": rows,
        "units": "pixels",
        "reason": None if rows[-1]["valid"] else "insufficient visible paired points",
        "limitations": "2D translation comparison only; not proof of grasp or 3D rigidity",
    }
