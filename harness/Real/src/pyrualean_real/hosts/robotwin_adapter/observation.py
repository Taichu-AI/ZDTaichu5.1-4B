"""Project a single immutable recording into the RoboTwin camera convention."""
import json

import numpy as np
from PIL import Image

from pyrualean._backend import ToolError
from ..real_robot_common.paths import load_config
from .frames import WORLD, tcp_rotation, vector

VIEWS = {"head": "head", "left_wrist": "hand_left", "right_wrist": "hand_right"}
SIZE = (320, 240)


def wrist_mount(mount, correction, joints):
    """Blend near the measured joint paths, in physical base coordinates."""
    fallback = np.asarray(correction["fallback_mount"], dtype=float).reshape(4, 4)
    if joints is None:
        return fallback, np.zeros(3), 0.
    q = vector(joints, 6)
    paths = [np.asarray(path, dtype=float) for path in correction["paths_rad"]]
    # Project onto each segment independently. The two runs are separate paths.
    starts = np.concatenate([path[:-1] for path in paths])
    steps = np.concatenate([np.diff(path, axis=0) for path in paths])
    fraction = np.sum((q - starts) * steps, axis=1) / np.maximum(np.sum(steps**2, axis=1), 1e-15)
    closest = starts + np.clip(fraction, 0, 1)[:, None] * steps
    distance = np.degrees(np.min(np.linalg.norm(q - closest, axis=1)))
    inner, outer = correction["full_deg"], correction["fallback_deg"]
    if not (0 <= inner < outer and np.isfinite(distance)):
        raise ValueError("invalid wrist calibration range")
    if distance >= outer:
        # Separate approach region, outside the original roll calibration.
        approach = correction.get("approach")
        if approach is not None:
            return wrist_mount(np.asarray(approach["mount"]).reshape(4, 4), approach, q)
        return fallback, np.zeros(3), 0.

    fit = correction["fit"]
    measured = np.concatenate(paths)
    features = np.clip(q, measured.min(0), measured.max(0))[[1, 3, 5]]
    mm = (features - fit["mean_rad"]) @ np.asarray(fit["mm_per_rad"]) + fit["mean_mm"]
    weight = 1.
    if distance > inner:
        from scipy.spatial.transform import Rotation
        t = (outer - distance) / (outer - inner)
        weight = float(t*t*(3 - 2*t))
        old = Rotation.from_matrix(fallback[:3, :3])
        delta = old.inv() * Rotation.from_matrix(mount[:3, :3])
        mount = fallback + weight * (mount - fallback)
        mount[:3, :3] = (old * Rotation.from_rotvec(delta.as_rotvec() * weight)).as_matrix()
    return mount, -weight * vector(mm, 3) / 1000, weight


def camera_meta(config, arm, frames, side):
    mount = np.asarray(config["mount"]).reshape(4, 4)
    parent = np.eye(4)
    details = {}
    if arm is not None:
        parent[:3, :3] = tcp_rotation(arm["tcp_rotation"])
        parent[:3, 3] = arm["tcp_xyz_m"]
        if "wrist_correction" in config:
            mount, offset, weight = wrist_mount(
                mount, config["wrist_correction"], arm.get("joints_rad"))
            parent[:3, 3] += offset
            details = dict(wrist_calibration_weight=weight, wrist_offset_base_m=offset.tolist())
    parent[:3, 3] += frames.base_shift(side)
    transform = np.eye(4)
    transform[:3, :3] = WORLD
    transform[:3, 3] = frames.origin
    cv = transform @ parent @ mount
    sx, sy = SIZE[0] / config["width"], SIZE[1] / config["height"]
    k = [[config["fx"] * sx, 0, (config["cx"] + .5) * sx - .5],
         [0, config["fy"] * sy, (config["cy"] + .5) * sy - .5], [0, 0, 1]]
    return dict(intrinsic_K=k, extrinsic_cv=np.linalg.inv(cv)[:3].tolist(),
                cam2world_gl=(cv @ np.diag([1, -1, -1, 1])).tolist(),
                width=SIZE[0], height=SIZE[1], **details)


def project(depth, meta):
    rows, cols = np.indices(depth.shape)
    rays = np.stack([cols, rows, np.ones_like(cols)], axis=-1)
    camera = rays @ np.linalg.inv(meta["intrinsic_K"]).T * depth[..., None]
    cv = np.asarray(meta["cam2world_gl"]) @ np.diag([1, -1, -1, 1])
    return (camera @ cv[:3, :3].T + cv[:3, 3]).astype(np.float32)


def recorded_intrinsics(config, info):
    k = np.asarray(info["K"], dtype=float).reshape(3, 3)
    if (not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0., 0., 1.]) or k[0, 1] or k[1, 0]):
        raise ValueError("invalid recorded camera matrix")
    if not np.allclose(info["D"], 0):
        raise ValueError("nonzero distortion requires rectification before projection")
    if config.get("intrinsics_source", "calibration") == "calibration":
        return config
    return dict(config, fx=k[0, 0], fy=k[1, 1], cx=k[0, 2], cy=k[1, 2])


def convert(folder, out, raw, frames, calibration, rgbd=None):
    config = load_config(calibration, robot="agilex")
    cameras = config.get("calibration", config)["cameras"]
    maps = {}
    for view, name in VIEWS.items():
        config = cameras[name]
        if rgbd is not None:
            config = recorded_intrinsics(config, rgbd["cameras"][name])
            if not (folder / f"{name}_depth.npz").is_file():
                raise ValueError(f"missing aligned depth for {name}")
        arm = None if view == "head" else raw[view.split("_")[0]]
        # The fixed head camera was calibrated relative to the LEFT base.
        side = "right" if view == "right_wrist" else "left"
        meta = camera_meta(config, arm, frames, side)
        (out / f"{view}_camera_meta.json").write_text(json.dumps(meta))
        size = (config["width"], config["height"])
        with Image.open(folder / f"{name}.png") as image:
            if image.size != size:
                raise ValueError(f"{name} RGB size differs from calibration")
            image.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR).save(out / f"{view}_rgb.png")
        depth_path = folder / f"{name}_depth.npz"
        world_path = folder / f"{name}_world_xyz.npy"
        if depth_path.is_file():
            with np.load(depth_path, allow_pickle=False) as archive:
                depth = archive["array"].astype(np.float32)
            if depth.shape != size[::-1]:
                raise ValueError(f"unaligned depth for {name}")
            depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
            depth = np.array(Image.fromarray(depth).resize(SIZE, Image.Resampling.NEAREST))
            np.save(out / f"{view}_depth.npy", depth)
            maps[view] = project(depth, meta)
        elif world_path.is_file():
            xyz = np.load(world_path, allow_pickle=False)
            if xyz.shape != (*size[::-1], 3):
                raise ValueError(f"unaligned map for {name}")
            resized = np.stack([np.array(Image.fromarray(xyz[..., i].astype(np.float32))
                               .resize(SIZE, Image.Resampling.NEAREST)) for i in range(3)], -1)
            maps[view] = frames.points(resized + frames.base_shift(side)).astype(np.float32)
        if view in maps:
            np.save(out / f"{view}_world_xyz.npy", maps[view])
    return maps


def query(name, args, maps):
    view = args["view"]
    if view not in maps:
        raise ToolError(name, f"no recorded world map for {view}")
    world = maps[view]
    h, w = world.shape[:2]
    result = dict(success=True, view=view, step_idx=0, image_shape=[h, w])
    if name == "sample_world_xyz":
        samples = []
        radius = args["neighborhood"]
        for row, col in args["pixels"]:
            if not (0 <= row < h and 0 <= col < w):
                raise ToolError(name, "pixel_out_of_bounds")
            region = world[max(0,row-radius):row+radius+1, max(0,col-radius):col+radius+1]
            valid = region[np.isfinite(region).all(axis=2)]
            if not len(valid):
                raise ToolError(name, "no_valid_world_points")
            samples.append(dict(pixel=[row, col], xyz=np.median(valid, axis=0).tolist(),
                                valid_points=len(valid)))
        return dict(result, samples=samples)
    a, b, c, d = args["bbox"]
    if not (0 <= a < c <= h and 0 <= b < d <= w):
        raise ToolError(name, "bbox_out_of_bounds")
    region = world[a:c, b:d]
    rows, cols = np.nonzero(np.isfinite(region).all(axis=2))
    xyz = region[rows, cols]
    if not len(xyz):
        raise ToolError(name, "no_valid_world_points")
    indices = np.linspace(0, len(xyz)-1, min(len(xyz), args["max_points"])).astype(int)
    points = [dict(pixel=[int(rows[i])+a, int(cols[i])+b], xyz=xyz[i].tolist()) for i in indices]
    return dict(result, points=points, valid_points=len(xyz), xyz_min=xyz.min(0).tolist(),
                xyz_max=xyz.max(0).tolist(), xyz_median=np.median(xyz, 0).tolist())
