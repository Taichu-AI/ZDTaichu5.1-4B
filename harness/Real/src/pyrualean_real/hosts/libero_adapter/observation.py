"""LIBERO image artifacts, observation envelopes and spatial queries."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from pyrualean._backend import ToolError
from pyrualean.libero import LiberoRobot

SIZES = {"high": 1024, "low": 256}


def resize(array, size):
    h, w = array.shape[:2]
    samples = (np.arange(size) + .5) / size
    return array[(samples * h).astype(int)[:, None], (samples * w).astype(int)]




def convert(tcp, depth, native_world, camera, frames):
    transform = frames.world @ tcp
    if camera is not None:
        transform = transform @ camera.mount
    world = None
    if native_world is not None:
        world = frames.points(native_world)
    elif depth is not None and camera is not None:
        points = camera.points(depth)
        world = points @ transform[:3, :3].T + transform[:3, 3]
    if world is not None and depth is not None:
        world[~np.isfinite(depth) | (depth <= 0)] = np.nan
    return frames.observe(tcp), transform, world


def state_envelope(step, task, eef, width, *, objects=(), truncated=False):
    state = dict(robot0_eef_pos=eef[:3, 3].tolist(),
                 robot0_eef_quat=Rotation.from_matrix(eef[:3, :3]).as_quat().tolist(),
                 robot0_gripper_qpos=[width / 2, -width / 2], object_names=list(objects))
    return dict(step=step, state=state, task_language=task, terminated=False, truncated=truncated)


class Frame:
    def __init__(self, folder, envelope, rgb, depth, world, camera, world_camera, *, sight=None):
        self.folder, self.envelope = Path(folder), envelope
        self.step, self.sight = envelope["step"], sight
        self.files, self.meta = {}, {}
        self.folder.mkdir(parents=True)
        (self.folder / "state.json").write_text(json.dumps(envelope, ensure_ascii=False, allow_nan=False))
        h, w = rgb.shape[:2]
        if depth is not None and depth.shape != (h, w):
            raise ValueError("RGB and depth dimensions differ")
        if world is not None and world.shape != (h, w, 3):
            raise ValueError("RGB and world map dimensions differ")
        for res, size in SIZES.items():
            image = self.folder / LiberoRobot.IMAGE_ARTIFACTS["wrist", res]
            Image.fromarray(resize(rgb, size)).save(image)
            points = self.folder / LiberoRobot.WORLD_MAP_ARTIFACTS["wrist", res]
            if world is not None:
                np.savez(points, array=resize(world, size).astype(np.float32))
            suffix = "_depth_high.npz" if res == "high" else "_depth.npz"
            if depth is not None:
                np.savez(self.folder / ("wrist" + suffix), array=resize(depth, size))
            for cam in LiberoRobot.CAMERAS:
                self.files[LiberoRobot.IMAGE_ARTIFACTS[cam, res]] = image
                if world is not None:
                    self.files[LiberoRobot.WORLD_MAP_ARTIFACTS[cam, res]] = points
                if depth is not None:
                    self.files[cam + suffix] = self.folder / ("wrist" + suffix)
            if camera is not None:
                fx, fy, cx, cy = camera.intrinsics((h, w))
                self.meta[res] = dict(width=size, height=size, fx=fx * size / w, fy=fy * size / h,
                                      cx=(cx + .5) * size / w - .5, cy=(cy + .5) * size / h - .5,
                                      world_from_camera=world_camera.tolist())

    def query(self, name, args, sam):
        cam, res = args["camera"], args.get("resolution", "high")
        if cam not in LiberoRobot.CAMERAS or res not in SIZES:
            raise ToolError(name, "invalid camera or resolution")
        if name == "view_camera_meta":
            return dict(camera_meta=self.meta)
        world = None
        path = self.files.get(LiberoRobot.WORLD_MAP_ARTIFACTS[cam, res])
        if path:
            with np.load(path, allow_pickle=False) as archive:
                world = archive["array"]
        if name == "segment":
            if sam is None or self.sight is None:
                raise ToolError(name, "SAM3 is not configured")
            sight = self.sight()
            with Image.open(self.files[LiberoRobot.IMAGE_ARTIFACTS[cam, res]]) as image:
                rgb = np.asarray(image.convert("RGB"))
            payload = sight.segment(sam, rgb, world=world, **dict(args, step=self.step))
            mask = payload.pop("mask", None)
            if mask is not None:
                filename = f"{cam}_segment_overlay_{len(self.files)}.png"
                self.files[filename] = self.folder / filename
                Image.fromarray(sight.overlay(rgb, mask)).save(self.files[filename])
                payload["overlay_artifact"] = filename
            return payload
        if world is None:
            raise ToolError(name, "no depth recorded for this step")
        size = SIZES[res]
        info = dict(step=self.step, camera=cam, resolution=res, image_size=[size, size])
        if "row" in args:
            row, col = args["row"], args["col"]
            if not (0 <= row < size and 0 <= col < size and np.isfinite(world[row, col]).all()):
                raise ToolError(name, "pixel outside image or without valid depth")
            return dict(info, world_xyz=world[row, col].tolist(), pixel=[row, col])
        top, bottom = args["row_range"]
        left, right = args["col_range"]
        if not (0 <= top < bottom <= size and 0 <= left < right <= size):
            raise ToolError(name, "invalid image region")
        points = world[top:bottom, left:right]
        z = points[..., 2]
        valid = (np.isfinite(points).all(axis=2) & (z >= args.get("z_min", -np.inf))
                 & (z <= args.get("z_max", np.inf)))
        points = points[valid]
        if not len(points):
            raise ToolError(name, "no valid points in region")
        median = np.median(points, axis=0)
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        center[2] = median[2]
        return dict(info, n_valid=len(points), center_xyz=center.tolist(), median_xyz=median.tolist())
