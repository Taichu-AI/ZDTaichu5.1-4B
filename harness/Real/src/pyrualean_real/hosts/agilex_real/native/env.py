"""ROS 1 feedback, synchronization and command transport for agilex_aloha."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, fields
from functools import partial
from math import isfinite
from threading import Condition, Event
from time import monotonic
from typing import Any

import numpy as np

from pyrualean._backend import EpisodeFinished
from .constants import ARMS, CAMERAS, GRIPPER_STROKE_M
from pyrualean_real.hosts.real_robot_common.sight import decode_depth_message, depth_camera_name

# Policy-facing camera names mapped to the ROS 1 topics.  The front camera is
# the head view; camera_l and camera_r are the wrist cameras.
CAMERA_TOPICS = {
    "hand_left": "/camera_l/color/image_raw",
    "hand_right": "/camera_r/color/image_raw",
    "head": "/camera_f/color/image_raw",
    "hand_left_depth": "/camera_l/depth/image_raw",
    "hand_right_depth": "/camera_r/depth/image_raw",
    "head_depth": "/camera_f/depth/image_raw",
}
#: A ``CAMERA_TOPICS`` key ending in ``depth`` (e.g. ``hand_right_depth``) is a
#: measured depth stream for the camera named by the key without that suffix
#: (``hand_right``).  Its frames become that camera's depth map directly, so the
#: host never asks Depth Anything 3 for that camera's depth.
_RGB_TOPICS = tuple(
    (name, topic) for name, topic in CAMERA_TOPICS.items() if not name.endswith("depth")
)
_DEPTH_TOPICS = tuple(
    (depth_camera_name(name), topic)
    for name, topic in CAMERA_TOPICS.items()
    if name.endswith("depth")
)

# Each arm's JointState carries six arm joints followed by the gripper joint.
# The Piper driver publishes these as joint0..joint6.
JOINT_NAMES = tuple(f"joint{i}" for i in range(0, 7))

_IMG_ENCODING_CHANNELS = {
    "bgr8": 3,
    "rgb8": 3,
    "bgra8": 4,
    "rgba8": 4,
    "mono8": 1,
}


def decode_rgb_message(message: Any) -> np.ndarray:
    """Decode ``sensor_msgs/Image`` into an HxWx3 uint8 RGB array without cv_bridge."""
    encoding = str(message.encoding).lower()
    channels = _IMG_ENCODING_CHANNELS.get(encoding)
    if channels is None:
        raise ValueError(f"unsupported image encoding: {message.encoding}")
    width, height = int(message.width), int(message.height)
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid image size {width}x{height}")
    row_bytes = width * channels
    step = int(message.step) or row_bytes
    if step < row_bytes:
        raise ValueError(f"image row step {step} is smaller than {row_bytes} bytes")

    data = message.data
    if isinstance(data, str):
        buf = np.frombuffer(data.encode("latin-1"), dtype=np.uint8)
    elif isinstance(data, np.ndarray):
        buf = np.asarray(data, dtype=np.uint8).reshape(-1)
    else:
        buf = np.frombuffer(data, dtype=np.uint8)
    if buf.size < step * height:
        raise ValueError(
            f"image buffer has {buf.size} bytes, expected at least {step * height}"
        )
    rows = buf[: step * height].reshape(height, step)
    if step == row_bytes:
        image = rows.reshape(height, width, channels)
    else:
        image = rows[:, :row_bytes].reshape(height, width, channels)

    if encoding == "rgb8":
        return np.ascontiguousarray(image)
    if encoding == "bgr8":
        return np.ascontiguousarray(image[:, :, ::-1])
    if encoding == "bgra8":
        return np.ascontiguousarray(image[:, :, [2, 1, 0]])
    if encoding == "rgba8":
        return np.ascontiguousarray(image[:, :, :3])
    # mono8
    return np.ascontiguousarray(np.repeat(image, 3, axis=2))


def _ensure_rospy_node(name: str, anonymous: bool = False) -> Any:
    """Initialise one ROS 1 node per process and return the ``rospy`` module."""
    try:
        import rospy
    except ImportError as exc:
        raise RuntimeError(
            f"ROS 1 environment unavailable ({exc}); "
            "source a ROS 1 setup that provides rospy and sensor_msgs"
        ) from exc
    core = getattr(rospy, "core", None)
    if core is not None and core.is_initialized():
        return rospy
    try:
        rospy.init_node(name, anonymous=anonymous, disable_signals=True)
    except Exception:
        if core is None or not core.is_initialized():
            raise
    return rospy


@dataclass(frozen=True)
class RosConfig:
    """Joint order (six arm joints plus the gripper) and ROS 1 topics."""

    joint_names: tuple[str, ...] = JOINT_NAMES
    cameras: tuple[tuple[str, str], ...] = _RGB_TOPICS
    depth_cameras: tuple[tuple[str, str], ...] = _DEPTH_TOPICS
    joint_left_topic: str = "/puppet/joint_left"
    joint_right_topic: str = "/puppet/joint_right"
    cmd_left_topic: str = "/master/joint_left"
    cmd_right_topic: str = "/master/joint_right"
    gripper_offset: float = 0.0
    sync_slop: float = 0.1
    wait_timeout: float = 5.0
    max_feedback_age: float = 0.6

    def __post_init__(self) -> None:
        count = len(self.joint_names)
        if count != 7 or len(set(self.joint_names)) != count:
            raise ValueError("--joint-names needs six arm joints followed by the gripper joint")
        if any(not isinstance(name, str) or not name for name in self.joint_names):
            raise ValueError("--joint-names entries must be non-empty strings")
        if not self.cameras or len(dict(self.cameras)) != len(self.cameras):
            raise ValueError("select between one and three distinct cameras")
        if any(name not in CAMERAS for name, _ in self.cameras):
            raise ValueError(f"camera names must come from {CAMERAS}")
        if len({topic for _, topic in self.cameras}) != len(self.cameras):
            raise ValueError("each selected camera needs a distinct topic")
        if any(not topic for _, topic in self.cameras):
            raise ValueError("camera topics must be non-empty")
        if len(dict(self.depth_cameras)) != len(self.depth_cameras):
            raise ValueError("each measured depth camera needs one distinct name")
        if any(camera not in CAMERAS for camera, _ in self.depth_cameras):
            raise ValueError(f"depth camera names must come from {CAMERAS}")
        if any(not topic for _, topic in self.depth_cameras):
            raise ValueError("depth camera topics must be non-empty")
        if len({topic for _, topic in self.depth_cameras}) != len(self.depth_cameras):
            raise ValueError("each measured depth camera needs a distinct topic")
        if any(topic in {t for _, t in self.cameras} for _, topic in self.depth_cameras):
            raise ValueError("depth camera topics must differ from the RGB camera topics")
        selected = {camera for camera, _ in self.cameras}
        unpaired = [camera for camera, _ in self.depth_cameras if camera not in selected]
        if unpaired:
            raise ValueError(f"depth cameras {unpaired} have no selected RGB camera")
        for name in (
            "joint_left_topic",
            "joint_right_topic",
            "cmd_left_topic",
            "cmd_right_topic",
        ):
            if not getattr(self, name):
                raise ValueError(f"{name} must be a non-empty topic")
        if self.joint_left_topic == self.joint_right_topic:
            raise ValueError("left and right joint topics must be distinct")
        if self.cmd_left_topic == self.cmd_right_topic:
            raise ValueError("left and right command topics must be distinct")
        timings = (self.sync_slop, self.wait_timeout, self.max_feedback_age)
        if not all(isfinite(value) and value > 0 for value in timings):
            raise ValueError("sync slop, wait timeout and feedback age must be positive")
        if not isfinite(self.gripper_offset):
            raise ValueError("gripper offset must be finite")


def add_ros_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("agilex_aloha feedback and ROS topics")
    group.add_argument(
        "--joint-names",
        nargs="+",
        default=list(JOINT_NAMES),
        metavar="NAME",
        help="joint order in each arm's JointState: six arm joints then the gripper joint "
        "(default: joint0..joint6)",
    )
    group.add_argument("--cameras", nargs="+", choices=CAMERAS, default=CAMERAS)
    group.add_argument(
        "--cam-topics", nargs="+", metavar="TOPIC", help="ROS topics in the same order as --cameras"
    )
    for name in (
        "joint_left_topic",
        "joint_right_topic",
        "cmd_left_topic",
        "cmd_right_topic",
    ):
        group.add_argument("--" + name.replace("_", "-"), default=getattr(RosConfig, name))
    for name in ("sync_slop", "wait_timeout", "max_feedback_age", "gripper_offset"):
        group.add_argument(
            "--" + name.replace("_", "-"), type=float, default=getattr(RosConfig, name)
        )


def ros_config(args: argparse.Namespace) -> RosConfig:
    topics = args.cam_topics or [CAMERA_TOPICS[camera] for camera in args.cameras]
    if len(topics) != len(args.cameras):
        raise ValueError("--cam-topics must contain one topic per selected camera")
    return RosConfig(
        joint_names=tuple(args.joint_names),
        cameras=tuple(zip(args.cameras, topics)),
        **{
            field.name: getattr(args, field.name)
            for field in fields(RosConfig)
            if field.name not in {"joint_names", "cameras", "depth_cameras"}
        },
    )


@dataclass(frozen=True)
class Observation:
    joints: tuple[float, ...]
    joint_received_at: float
    rgb: dict[str, Any]
    grippers: dict[str, tuple[float, float]]  # finger distance in metres, local receive time
    #: Measured depth maps (H x W metres, NaN where no reading) by RGB camera,
    #: present only for cameras with a ``*depth`` stream in ``CAMERA_TOPICS``.
    depths: dict[str, Any] = field(default_factory=dict)


class TcpObservationSource:
    """Cache synchronized RGB/depth frames and the latest two-arm joint and gripper samples."""

    def __init__(self, config: RosConfig, cancelled: Event) -> None:
        try:
            import rospy
            from sensor_msgs.msg import Image, JointState
        except ImportError as exc:
            raise RuntimeError(
                f"ROS 1 environment unavailable ({exc}); "
                "source a ROS 1 setup that provides rospy and sensor_msgs"
            ) from exc

        self._config = config
        self._cancelled = cancelled
        self._rospy = _ensure_rospy_node("pyrualean_agilex_aloha_feedback", anonymous=True)
        self._changed = Condition()
        self._joints: tuple[tuple[float, ...], float] | None = None
        self._arm_joints: dict[str, tuple[tuple[float, ...], float]] = {}
        self._images: dict[str, tuple[np.ndarray, float, float]] = {}
        self._depths: dict[str, tuple[np.ndarray, float, float]] = {}
        self._grippers: dict[str, tuple[float, float]] = {}
        self._error: Exception | None = None

        self._subscribers = [
            rospy.Subscriber(
                topic,
                Image,
                partial(self._on_image, camera),
                queue_size=1,
            )
            for camera, topic in config.cameras
        ]
        self._subscribers.extend(
            rospy.Subscriber(
                topic,
                Image,
                partial(self._on_depth, camera),
                queue_size=1,
            )
            for camera, topic in config.depth_cameras
        )
        for arm, topic in zip(
            ARMS, (config.joint_left_topic, config.joint_right_topic)
        ):
            self._subscribers.append(
                rospy.Subscriber(
                    topic,
                    JointState,
                    partial(self._on_joints, arm),
                    queue_size=5,
                )
            )

    def _on_image(self, camera: str, message: Any) -> None:
        try:
            rgb = decode_rgb_message(message)
        except Exception as exc:  # noqa: BLE001 - malformed frames are skipped
            logger = getattr(self._rospy, "logwarn_throttle", None)
            if logger is not None:
                logger(2.0, f"RGB decode failed on {camera}: {exc}")
            return
        stamp = 0.0
        header = getattr(message, "header", None)
        if header is not None and getattr(header, "stamp", None) is not None:
            try:
                stamp = float(header.stamp.to_sec())
            except Exception:
                stamp = 0.0
        with self._changed:
            self._images[camera] = (rgb, stamp, monotonic())
            self._changed.notify_all()

    def _on_depth(self, camera: str, message: Any) -> None:
        try:
            depth = decode_depth_message(message)
        except Exception as exc:  # noqa: BLE001 - malformed frames are skipped
            logger = getattr(self._rospy, "logwarn_throttle", None)
            if logger is not None:
                logger(2.0, f"depth decode failed on {camera}: {exc}")
            return
        stamp = 0.0
        header = getattr(message, "header", None)
        if header is not None and getattr(header, "stamp", None) is not None:
            try:
                stamp = float(header.stamp.to_sec())
            except Exception:
                stamp = 0.0
        with self._changed:
            self._depths[camera] = (depth, stamp, monotonic())
            self._changed.notify_all()

    def _extract_joints(self, message: Any) -> tuple[tuple[float, ...], float] | None:
        positions = [float(value) for value in message.position]
        names = [str(name) for name in getattr(message, "name", ())]
        expected = len(self._config.joint_names)
        if len(positions) < expected:
            return None
        if names and len(names) == len(positions):
            by_name = dict(zip(names, positions))
            if all(name in by_name for name in self._config.joint_names):
                ordered = [by_name[name] for name in self._config.joint_names]
            else:
                ordered = positions[:expected]
        else:
            ordered = positions[:expected]
        if not all(isfinite(value) for value in ordered):
            return None
        return tuple(ordered[:6]), float(ordered[6])

    def _on_joints(self, arm: str, message: Any) -> None:
        extracted = self._extract_joints(message)
        if extracted is None:
            return
        q6, gripper = extracted
        now = monotonic()
        with self._changed:
            self._arm_joints[arm] = (q6, now)
            self._grippers[arm] = (gripper, now)
            if all(side in self._arm_joints for side in ARMS):
                left_q, left_t = self._arm_joints["left"]
                right_q, right_t = self._arm_joints["right"]
                self._joints = (left_q + right_q, min(left_t, right_t))
            self._changed.notify_all()

    def _images_ready(self, now: float) -> bool:
        entries = []
        for camera, _ in self._config.cameras:
            entry = self._images.get(camera)
            if entry is None:
                return False
            entries.append(entry)
        for camera, _ in self._config.depth_cameras:
            entry = self._depths.get(camera)
            if entry is None:
                return False
            entries.append(entry)
        cutoff = now - self._config.max_feedback_age
        if any(recv < cutoff for _, _, recv in entries):
            return False
        stamps = [stamp for _, stamp, _ in entries if stamp > 0.0]
        if len(stamps) == len(entries) and max(stamps) - min(stamps) > self._config.sync_slop:
            return False
        return True

    def read(
        self, *, images: bool = True, after: float = -1.0, timeout: float | None = None
    ) -> Observation:
        deadline = monotonic() + (self._config.wait_timeout if timeout is None else timeout)
        with self._changed:
            while True:
                if self._cancelled.is_set():
                    raise EpisodeFinished("cancelled")
                if self._error is not None:
                    raise RuntimeError("ROS 1 feedback subscriber stopped") from self._error
                now = monotonic()
                cutoff = now - self._config.max_feedback_age
                joint = self._joints
                joint_ready = joint is not None and joint[1] >= cutoff and joint[1] > after
                image_ready = not images or self._images_ready(now)
                if joint_ready and image_ready:
                    rgb = (
                        {
                            camera: self._images[camera][0].copy()
                            for camera, _ in self._config.cameras
                        }
                        if images
                        else {}
                    )
                    depths = (
                        {
                            camera: self._depths[camera][0].copy()
                            for camera, _ in self._config.depth_cameras
                        }
                        if images
                        else {}
                    )
                    return Observation(joint[0], joint[1], rgb, self._grippers.copy(), depths)
                if now >= deadline:
                    missing = []
                    if not joint_ready:
                        missing.append(
                            f"joint feedback on {self._config.joint_left_topic} and "
                            f"{self._config.joint_right_topic}"
                        )
                    if not image_ready:
                        expected = f"synchronized RGB on {dict(self._config.cameras)}"
                        if self._config.depth_cameras:
                            expected += f" and depth on {dict(self._config.depth_cameras)}"
                        missing.append(expected)
                    raise TimeoutError("timed out waiting for " + " and ".join(missing))
                self._changed.wait(deadline - now)

    def latest_joints(self) -> tuple[float, ...] | None:
        with self._changed:
            return None if self._joints is None else self._joints[0]

    def latest_gripper(self, arm: str) -> float | None:
        with self._changed:
            sample = self._grippers.get(arm)
            return None if sample is None else sample[0]

    def wake(self) -> None:
        with self._changed:
            self._changed.notify_all()

    def close(self) -> None:
        for subscriber in self._subscribers:
            try:
                subscriber.unregister()
            except Exception:  # noqa: BLE001 - shutdown is best effort
                pass
        self._subscribers = []
        self.wake()


class TcpJointPublisher:
    """Publish joint and gripper commands over the ROS 1 master topics.

    Each arm command is one ``sensor_msgs/JointState`` with the six arm joints
    followed by the finger distance in metres (clamped to ``[0, GRIPPER_STROKE_M]``).
    """

    def __init__(self, config: RosConfig) -> None:
        try:
            import rospy
            from sensor_msgs.msg import JointState
        except ImportError as exc:
            raise RuntimeError(
                f"ROS 1 environment unavailable ({exc}); "
                "source a ROS 1 setup that provides rospy and sensor_msgs"
            ) from exc
        self._config = config
        self._rospy = _ensure_rospy_node("pyrualean_agilex_aloha_publisher")
        self._JointState = JointState
        self._joint_names = [str(name) for name in config.joint_names]
        self._publishers = {
            "left": rospy.Publisher(config.cmd_left_topic, JointState, queue_size=10),
            "right": rospy.Publisher(config.cmd_right_topic, JointState, queue_size=10),
        }

    def _clamp(self, value: float) -> float:
        return float(np.clip(value + self._config.gripper_offset, 0.0, GRIPPER_STROKE_M))

    def _message(self, q6: Sequence[float], gripper: float) -> Any:
        message = self._JointState()
        message.header.stamp = self._rospy.Time.now()
        message.name = list(self._joint_names)
        message.position = [float(v) for v in q6] + [float(gripper)]
        return message

    def joints(self, q12: Sequence[float], grippers: dict[str, float]) -> None:
        values = [float(v) for v in q12]
        if len(values) != 12:
            raise ValueError(f"expected 12 arm joints (left 6, right 6), got {len(values)}")
        for arm, start in (("left", 0), ("right", 6)):
            if arm not in grippers or not isfinite(float(grippers[arm])):
                raise ValueError(f"missing finite gripper command for the {arm} arm")
            self._publishers[arm].publish(
                self._message(values[start : start + 6], self._clamp(float(grippers[arm])))
            )

    def gripper(self, arm: str, value: float, q12: Sequence[float]) -> None:
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
        values = [float(v) for v in q12]
        if len(values) != 12:
            raise ValueError(f"expected 12 arm joints (left 6, right 6), got {len(values)}")
        start = 0 if arm == "left" else 6
        self._publishers[arm].publish(
            self._message(values[start : start + 6], self._clamp(float(value)))
        )

    def close(self) -> None:
        for publisher in self._publishers.values():
            try:
                publisher.unregister()
            except Exception:  # noqa: BLE001 - shutdown is best effort
                pass
        self._publishers = {}


class AgilexAlohaEnv:
    """Own one ROS 1 feedback session and its optional command publisher."""

    def __init__(self, config: RosConfig, *, execute: bool, publish_rate: float,
                 publisher_factory=None) -> None:
        if not isfinite(publish_rate) or publish_rate <= 0:
            raise ValueError("publish rate must be positive")
        self._config = config
        self._cancelled = Event()
        self._period = 1.0 / publish_rate
        self.published = 0
        self._gripper_commands: dict[str, float] = {}
        with ExitStack() as resources:
            self._source = TcpObservationSource(config, self._cancelled)
            resources.callback(self._source.close)
            factory = publisher_factory or TcpJointPublisher
            self._publisher = factory(config) if execute else None
            if self._publisher is not None:
                resources.callback(self._publisher.close)
            self._resources = resources.pop_all()

    @property
    def execute(self) -> bool:
        return self._publisher is not None

    def read(self, **kwargs: Any) -> Observation:
        return self._source.read(**kwargs)

    def _held_grippers(self) -> dict[str, float]:
        held: dict[str, float] = {}
        for arm in ARMS:
            if arm in self._gripper_commands:
                held[arm] = self._gripper_commands[arm]
            else:
                measured = self._source.latest_gripper(arm)
                held[arm] = 0.0 if measured is None else measured
        return held

    def send_joints(
        self, path: Sequence[Sequence[float]], extra_joints: Sequence[float] = ()
    ) -> float | None:
        if extra_joints:
            raise ValueError("agilex_aloha has no joints besides the two six-joint arms")
        if not len(path):
            return None
        sent_at = None
        for index, q12 in enumerate(path):
            if index:
                self._cancelled.wait(self._period)
            self._live_publisher().joints(q12, self._held_grippers())
            self.published += 1
            sent_at = monotonic()
        return sent_at

    def send_gripper(self, arm: str, value: float) -> None:
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
        publisher = self._live_publisher()
        joints = self._source.latest_joints()
        if joints is None:
            joints = self.read(images=False).joints
        publisher.gripper(arm, float(value), joints)
        self._gripper_commands[arm] = float(value)
        self.published += 1

    def _live_publisher(self) -> TcpJointPublisher:
        if self._cancelled.is_set():
            raise EpisodeFinished("cancelled")
        if self._publisher is None:
            raise RuntimeError(
                "commands cannot be published: the robot is in preview mode"
            )
        return self._publisher

    def cancel(self) -> None:
        self._cancelled.set()
        self._source.wake()

    def close(self) -> None:
        self.cancel()
        self._resources.close()
