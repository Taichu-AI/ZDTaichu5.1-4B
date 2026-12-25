"""ROS Noetic synchronized RGB-D observations for the AgileX host."""
import argparse
import json
from pathlib import Path
from collections import deque
from itertools import product
from threading import Event, Lock

import numpy as np
from PIL import Image

CAMERAS = {"head": "camera_f", "hand_left": "camera_l", "hand_right": "camera_r"}
SIDES = ("left", "right")
SLOP = .05
CAMERA_NS = 16_000_000
SUFFIXES = ('_rgb', '_depth', '_info')


def decode(msg, depth):
    code = msg.encoding.lower()
    if code not in (("16uc1", "32fc1") if depth else ("rgb8", "bgr8")):
        raise ValueError(f"unexpected encoding {code}")
    dtype = np.dtype({"16uc1": "u2", "32fc1": "f4"}.get(code, "u1"))
    dtype = dtype.newbyteorder(">" if msg.is_bigendian else "<")
    channels = 1 if depth else 3
    if msg.step < msg.width * channels * dtype.itemsize or len(msg.data) != msg.step * msg.height:
        raise ValueError("invalid image stride")
    raw = np.ndarray((msg.height, msg.width, channels), dtype, buffer=msg.data,
                     strides=(msg.step, channels*dtype.itemsize, dtype.itemsize))
    if not depth:
        return (raw[:, :, ::-1] if code == "bgr8" else raw).copy()
    z = raw[:, :, 0].astype(np.float32)
    if code == "16uc1":
        z /= 1000
    z[~np.isfinite(z) | (z <= 0)] = np.nan
    if not np.isfinite(z).any():
        raise ValueError("empty depth")
    return z


def temporal_depth(depths, rgbs, tolerance_m=.006):
    """Require three consistent depths at the latest RGB pixel, in camera metres."""
    if len(depths) != 5 or len(rgbs) != 5:
        raise ValueError("expected five RGB-D frames")
    stack = np.stack(depths)
    current = rgbs[-1].astype(np.int16)
    for z, rgb in zip(stack[:-1], rgbs[:-1]):
        # Exclude pixels from an earlier surface at moving colour boundaries.
        delta = np.abs(rgb - current)
        z[(delta[...,0] > 30) | (delta[...,1] > 30) | (delta[...,2] > 30)] = np.nan
    stack.sort(axis=0)  # NaNs sort last
    count = np.isfinite(stack).sum(axis=0)
    median = np.where(count == 3, stack[1], np.where(
        count == 4, (stack[1] + stack[2]) * .5, stack[2]))
    support = (np.abs(stack - median) <= tolerance_m).sum(axis=0)
    median[support < 3] = np.nan
    return median


def joint_values(msg):
    keys = ["joint%d" % i for i in range(7)]
    if sorted(msg.name) != keys or len(msg.position) != 7 or not np.isfinite(msg.position).all():
        raise ValueError("invalid joint feedback")
    return [float(msg.position[msg.name.index(k)]) for k in keys]


def filter_window(packets, name, pixels, depth):
    latest = packets[-1]
    stamps = [p[name+"_depth"].header.stamp.to_nsec() for p in packets]
    meta = dict(stamps_ns=stamps, raw_valid_fraction=float(np.isfinite(depth).mean()))
    if len(packets) != 5 or stamps[-1] - stamps[0] > 350_000_000:
        return depth, dict(meta, mode="single_short_or_stale")
    for side in SIDES:
        spread = np.ptp([joint_values(p[side]) for p in packets], axis=0)
        if spread[:6].max() > np.deg2rad(.1) or spread[6] > .001:
            return depth, dict(meta, mode="single_motion")
    depths, rgbs = [], []
    info = latest[name+"_info"]
    for packet in packets[:-1]:
        rgb, z, intr = [packet[name+s] for s in SUFFIXES]
        if (any((m.header.frame_id, m.height, m.width) !=
                (info.header.frame_id, info.height, info.width) for m in (rgb,z,intr))
                or list(intr.K) != list(info.K) or list(intr.D) != list(info.D)):
            raise ValueError(f"camera changed during burst: {name}")
        depths.append(decode(z, True))
        rgbs.append(decode(rgb, False))
    filtered = temporal_depth(depths+[depth], rgbs+[pixels])
    if not np.isfinite(filtered).any():
        raise ValueError(f"no consistent depth for {name}")
    return filtered, dict(meta, mode="median5", tolerance_m=.006, min_support=3)


def save(messages, out, packets=None):
    stamps = {key: m.header.stamp.to_nsec() for key, m in messages.items()}
    span = (max(stamps.values()) - min(stamps.values())) / 1e9
    if min(stamps.values()) <= 0 or span > SLOP:
        raise ValueError("invalid acquisition times")
    state = {}
    record = dict(stamps_ns=stamps, span_s=span, cameras={})
    arrays = {}
    for name in CAMERAS:
        rgb, z, info = [messages[name + suffix] for suffix in ("_rgb", "_depth", "_info")]
        if len({m.header.frame_id for m in (rgb, z, info)}) != 1:
            raise ValueError(f"frame mismatch for {name}")
        if len({(m.height, m.width) for m in (rgb, z, info)}) != 1:
            raise ValueError(f"resolution mismatch for {name}")
        times = [stamps[name+suffix] for suffix in SUFFIXES]
        if max(times) - min(times) > CAMERA_NS:
            raise ValueError(f"RGB-depth skew for {name}")
        pixels, depth = decode(rgb, False), decode(z, True)
        raw = depth
        if packets is not None:
            depth, stats = filter_window(packets, name, pixels, depth)
            record.setdefault("temporal_depth", {})[name] = stats
        arrays[name] = pixels, depth, raw
        record["cameras"][name] = dict(frame_id=rgb.header.frame_id, K=list(info.K),
            D=list(info.D), distortion_model=info.distortion_model, encoding=z.encoding,
            valid_fraction=float(np.isfinite(depth).mean()), median_m=float(np.nanmedian(depth)))
    for side in SIDES:
        msg = messages[side]
        q = joint_values(msg)
        state[side] = dict(joints_rad=q[:6], gripper_distance=q[6])
    out.mkdir(parents=True, exist_ok=False)
    for name, (pixels, depth, raw) in arrays.items():
        Image.fromarray(pixels).save(out / (name + ".png"))
        extra = {"raw_latest": raw} if raw is not depth else {}
        np.savez_compressed(out / (name + "_depth.npz"), array=depth, **extra)
    (out / "state.json").write_text(json.dumps(dict(state=state, rgbd=record), allow_nan=False))
    print("Saved one frame, span %.1f ms" % (span * 1000))


def capture():
    import rospy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a new output directory")
    rospy.init_node("pyrualean_rgbd_observer", anonymous=True, disable_rosout=True)
    capture_frame(args.out)


class FrameSync:
    """Match RGB-D first, then look up each wrist's joints at exposure time."""

    def __init__(self, frames=1):
        if frames not in (1, 5):
            raise ValueError("depth frames must be 1 or 5")
        self.target = frames
        self.first = Event()
        self.packets = []
        self.ready = Event()
        self.lock = Lock()
        self.packet = {}
        self.images = {n+s: deque(maxlen=3) for n in CAMERAS for s in SUFFIXES}
        # At 200 Hz, five joint samples span just 20 ms. RGB-D can arrive much later.
        self.joints = {s: deque(maxlen=64) for s in SIDES}
        self.latest = {}
        self.frames = {}

    def receive(self, msg, key):
        stamp = msg.header.stamp.to_nsec()
        with self.lock:
            if self.ready.is_set():
                return
            self.latest[key] = stamp
            if stamp <= 0:
                return
            if key in self.joints:
                self.joints[key].append((stamp, msg))
            else:
                self.images[key].appendleft((stamp, msg))
                name = key.rsplit("_", 1)[0]
                keys = [name+s for s in SUFFIXES]
                for group in product(*(self.images[k] for k in keys)):
                    times, messages = zip(*group)
                    if max(times) - min(times) <= CAMERA_NS:
                        self.frames[name] = dict(zip(keys, messages))
                        break
            if len(self.frames) != len(CAMERAS):
                return
            sample = {k: v for frame in self.frames.values() for k, v in frame.items()}
            for side, history in self.joints.items():
                exposure = sample["hand_"+side+"_rgb"].header.stamp.to_nsec()
                # Skip startup frames captured before joint feedback started.
                if not history or not history[0][0] <= exposure <= history[-1][0]:
                    return
                _, sample[side] = min(history, key=lambda item: abs(item[0]-exposure))
            times = [v.header.stamp.to_nsec() for v in sample.values()]
            if max(times) - min(times) <= SLOP * 1e9:
                if self.packets:
                    last = self.packets[-1]
                    if any(sample[k].header.stamp.to_nsec() <= last[k].header.stamp.to_nsec()
                           for k in self.images if not k.endswith("_info")):
                        return
                self.packet = sample
                self.packets.append(sample)
                self.first.set()
                if len(self.packets) == self.target:
                    self.ready.set()

    def diagnostic(self):
        with self.lock:
            missing = sorted((self.images.keys() | self.joints.keys()) - self.latest.keys())
            incomplete = sorted(CAMERAS.keys() - self.frames.keys())
            newest = max(self.latest.values(), default=0)
            lag = {k: round((newest-t)/1e6, 1) for k,t in self.latest.items()}
            return (f"no synchronized RGB-D frame in 15s; missing={missing}, "
                    f"incomplete_cameras={incomplete}, latest_stamp_lag_ms={lag}, "
                    f"camera_limit_ms={CAMERA_NS/1e6:g}, total_limit_ms={SLOP*1000:g}")


def capture_frame(out, depth_frames=1):
    import rospy
    from sensor_msgs.msg import CameraInfo, Image as RosImage, JointState

    topics = {}
    for name, ns in CAMERAS.items():
        topics[name+"_rgb"] = (f"/{ns}/color/image_raw", RosImage)
        topics[name+"_depth"] = (f"/{ns}/aligned_depth_to_color/image_raw", RosImage)
        topics[name+"_info"] = (f"/{ns}/color/camera_info", CameraInfo)
    for side in SIDES:
        topics[side] = (f"/puppet/joint_{side}", JointState)
    sync = FrameSync(depth_frames)
    subs = []
    try:
        for key, (topic, cls) in topics.items():
            subs.append(rospy.Subscriber(topic, cls, sync.receive, key,
                                         queue_size=3, buff_size=2**21))
        if not sync.first.wait(15):
            raise TimeoutError(sync.diagnostic())
        # Bound extra latency even if one camera stops after the first exposure.
        if not sync.ready.wait(.5):
            with sync.lock:
                sync.ready.set()
    finally:
        for sub in subs:
            sub.unregister()
    save(sync.packet, out, sync.packets if depth_frames > 1 else None)


if __name__ == "__main__":
    capture()
