"""ROS 2 feedback, synchronization and command transport for realMan."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, fields
from math import isfinite
from threading import Condition, Event, Lock, Thread
from time import monotonic
from typing import Any

import numpy as np

from pyrualean._backend import EpisodeFinished
from .constants import ARMS, CAMERAS, GRIPPER_STROKE_M
from pyrualean_real.hosts.real_robot_common.sight import decode_depth_message, depth_camera_name

CAMERA_TOPICS = {
    "hand_right": "/camera/color/image_raw",
    "hand_right_depth": "/camera/depth/image_raw"
}
#: A ``CAMERA_TOPICS`` key ending in ``depth`` (e.g. ``hand_right_depth``) is a
#: measured depth stream for the camera named by the key without that suffix
#: (``hand_right``).  Its frames become that camera's depth map directly, so the
#: host never asks Depth Anything 3 for that camera's depth.


def _depth_camera_name(key: str) -> str:
    """The RGB camera a ``*depth`` topic key (e.g. ``hand_right_depth``) belongs to."""

    return depth_camera_name(key)


_RGB_TOPICS = tuple(
    (name, topic) for name, topic in CAMERA_TOPICS.items() if not name.endswith("depth")
)
_DEPTH_TOPICS = tuple(
    (_depth_camera_name(name), topic)
    for name, topic in CAMERA_TOPICS.items()
    if name.endswith("depth")
)

#: Controller joint names of the six right-arm joints (used when the driver
#: reports them by name; positions[:6] is the fallback).
RIGHT_ARM_JOINT_NAMES = tuple(f"joint_{i}" for i in range(1, 7))

# Gripper command defaults measured on the RM65-B hardware.
GRIPPER_CMD_OFFSET = 0.0
GRIPPER_CMD_EFFORT = 5.0
GRIPPER_CMD_VELOCITY = 1.0

_IMG_ENCODING_CHANNELS = {
    "bgr8": 3,
    "rgb8": 3,
    "bgra8": 4,
    "rgba8": 4,
    "mono8": 1,
}


def decode_rgb_message(message: Any) -> np.ndarray:
    """Decode ``sensor_msgs/Image`` into an HxWx3 uint8 RGB array without cv_bridge.

    The ``cv_bridge`` shipped with ROS 2 Humble is a C++ extension built
    against NumPy 1.x and fails under NumPy 2.x, so the raw message buffer is
    reshaped here instead of going through ``imgmsg_to_cv2``.
    """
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

    if isinstance(message.data, np.ndarray):
        buf = np.asarray(message.data, dtype=np.uint8).reshape(-1)
    else:
        buf = np.frombuffer(message.data, dtype=np.uint8)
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


@dataclass(frozen=True)
class RosConfig:
    """Joint names in controller order (six right-arm joints) and ROS topics."""

    joint_names: tuple[str, ...] = RIGHT_ARM_JOINT_NAMES
    cameras: tuple[tuple[str, str], ...] = _RGB_TOPICS
    depth_cameras: tuple[tuple[str, str], ...] = _DEPTH_TOPICS
    joint_state_topic: str = "/right_arm/joint_states"
    gripper_right_topic: str = "/gripper/data"
    arm_cmd_topic: str = "/right_arm/rm_driver/movej_canfd_custom_cmd"
    gripper_right_cmd_topic: str = "/gripper/ctrl"
    gripper_offset: float = GRIPPER_CMD_OFFSET
    gripper_effort: float = GRIPPER_CMD_EFFORT
    gripper_velocity: float = GRIPPER_CMD_VELOCITY
    canfd_follow: bool = True
    sync_slop: float = 0.02
    wait_timeout: float = 5.0
    max_feedback_age: float = 0.6

    def __post_init__(self) -> None:
        count = len(self.joint_names)
        if count != 6 or len(set(self.joint_names)) != count:
            raise ValueError("--joint-names needs six distinct right-arm joint names")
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
        timings = (self.sync_slop, self.wait_timeout, self.max_feedback_age)
        if not all(isfinite(value) and value > 0 for value in timings):
            raise ValueError("sync slop, wait timeout and feedback age must be positive")
        if not isfinite(self.gripper_offset):
            raise ValueError("gripper offset must be finite")
        if not isfinite(self.gripper_effort) or self.gripper_effort < 0:
            raise ValueError("gripper effort must be finite and non-negative")
        if not isfinite(self.gripper_velocity) or self.gripper_velocity <= 0:
            raise ValueError("gripper velocity must be finite and positive")


def add_ros_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("realMan feedback and ROS topics")
    group.add_argument(
        "--joint-names",
        nargs="+",
        default=list(RIGHT_ARM_JOINT_NAMES),
        metavar="NAME",
        help="controller joint order for the six right-arm joints "
        "(default: joint_1..joint_6)",
    )
    group.add_argument("--cameras", nargs="+", choices=CAMERAS, default=CAMERAS)
    group.add_argument(
        "--cam-topics", nargs="+", metavar="TOPIC", help="ROS topics in the same order as --cameras"
    )
    for name in (
        "joint_state_topic",
        "gripper_right_topic",
        "arm_cmd_topic",
        "gripper_right_cmd_topic",
    ):
        group.add_argument("--" + name.replace("_", "-"), default=getattr(RosConfig, name))
    for name in (
        "sync_slop",
        "wait_timeout",
        "max_feedback_age",
        "gripper_offset",
        "gripper_effort",
        "gripper_velocity",
    ):
        group.add_argument(
            "--" + name.replace("_", "-"), type=float, default=getattr(RosConfig, name)
        )
    group.add_argument(
        "--canfd-follow",
        action=argparse.BooleanOptionalAction,
        default=RosConfig.canfd_follow,
        help="value of the Jointposcustom follow field (default: enabled)",
    )


def ros_config(args: argparse.Namespace) -> RosConfig:
    topics = args.cam_topics or [CAMERA_TOPICS[camera] for camera in args.cameras]
    if len(topics) != len(args.cameras):
        raise ValueError("--cam-topics must contain one topic per selected camera")
    return RosConfig(
        joint_names=tuple(args.joint_names),
        cameras=tuple(zip(args.cameras, topics, strict=True)),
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
    grippers: dict[str, tuple[float, float]]  # raw distance, local receive time
    #: Measured depth maps (H x W metres, NaN where no reading) by RGB camera,
    #: present only for cameras with a ``*depth`` stream in ``CAMERA_TOPICS``.
    depths: dict[str, Any] = field(default_factory=dict)


class TcpObservationSource:
    """Cache synchronized RGB/depth frames and the latest joint and gripper samples."""

    def __init__(self, config: RosConfig, cancelled: Event) -> None:
        import rclpy
        from data_msgs.msg import Gripper
        from message_filters import ApproximateTimeSynchronizer, Subscriber
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import (
            HistoryPolicy,
            QoSProfile,
            ReliabilityPolicy,
            qos_profile_sensor_data,
        )
        from sensor_msgs.msg import Image, JointState

        self._config = config
        self._cancelled = cancelled
        self._changed = Condition()
        self._joints: tuple[tuple[float, ...], float] | None = None
        self._images: tuple[dict[str, Any], dict[str, Any], float] | None = None
        self._grippers: dict[str, tuple[float, float]] = {}
        self._error: Exception | None = None

        state_qos = QoSProfile(
            depth=100,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )
        with ExitStack() as resources:
            context = Context()
            rclpy.init(args=[], context=context)
            resources.callback(context.try_shutdown)
            self._node = rclpy.create_node("pyrualean_realman_feedback", context=context)
            resources.callback(self._node.destroy_node)
            self._image_subs = [
                Subscriber(self._node, Image, topic, qos_profile=qos_profile_sensor_data)
                for _, topic in config.cameras
            ]
            self._depth_subs = [
                Subscriber(self._node, Image, topic, qos_profile=qos_profile_sensor_data)
                for _, topic in config.depth_cameras
            ]
            stream_subs = self._image_subs + self._depth_subs
            if len(stream_subs) == 1:
                self._sync = stream_subs[0]
            else:
                self._sync = ApproximateTimeSynchronizer(
                    stream_subs, queue_size=5, slop=config.sync_slop
                )
            self._sync.registerCallback(self._on_images)
            self._node.create_subscription(
                JointState, config.joint_state_topic, self._on_joints, state_qos
            )
            self._node.create_subscription(
                Gripper, config.gripper_right_topic, self._on_gripper, state_qos
            )
            executor = SingleThreadedExecutor(context=context)
            resources.callback(executor.shutdown)
            executor.add_node(self._node)
            self._thread = Thread(target=self._spin, args=(executor,), daemon=True)
            self._thread.start()
            self._resources = resources.pop_all()

    def _spin(self, executor: Any) -> None:
        try:
            executor.spin()
        except Exception as exc:  # noqa: BLE001 - surfaced by read()
            with self._changed:
                self._error = exc
                self._changed.notify_all()

    def _on_images(self, *messages: Any) -> None:
        rgb_count = len(self._config.cameras)
        try:
            rgb = {
                camera: decode_rgb_message(message)
                for (camera, _), message in zip(
                    self._config.cameras, messages[:rgb_count], strict=True
                )
            }
        except Exception as exc:  # noqa: BLE001 - a dropped frame must not stop feedback
            self._node.get_logger().warning(f"RGB decode failed: {exc}", throttle_duration_sec=2.0)
            return
        try:
            depths = {
                camera: decode_depth_message(message)
                for (camera, _), message in zip(
                    self._config.depth_cameras, messages[rgb_count:], strict=True
                )
            }
        except Exception as exc:  # noqa: BLE001 - a dropped frame must not stop feedback
            self._node.get_logger().warning(
                f"depth decode failed: {exc}", throttle_duration_sec=2.0
            )
            return
        with self._changed:
            self._images = rgb, depths, monotonic()
            self._changed.notify_all()

    def _extract_joints(self, message: Any) -> tuple[float, ...] | None:
        """Read the six joints by name, falling back to the first positions."""
        positions = [float(value) for value in message.position]
        if len(positions) < len(self._config.joint_names):
            return None
        names = list(message.name)
        if names and len(names) == len(message.position):
            by_name = dict(zip(names, positions, strict=True))
            if all(name in by_name for name in self._config.joint_names):
                return tuple(by_name[name] for name in self._config.joint_names)
        return tuple(positions[: len(self._config.joint_names)])

    def _on_joints(self, message: Any) -> None:
        try:
            joints = self._extract_joints(message)
        except (TypeError, ValueError):
            return
        if joints is not None and all(isfinite(value) for value in joints):
            with self._changed:
                self._joints = joints, monotonic()
                self._changed.notify_all()

    def _on_gripper(self, message: Any) -> None:
        distance = float(message.distance)
        if isfinite(distance):
            with self._changed:
                self._grippers["right"] = distance, monotonic()

    def read(
        self, *, images: bool = True, after: float = -1.0, timeout: float | None = None
    ) -> Observation:
        deadline = monotonic() + (self._config.wait_timeout if timeout is None else timeout)
        with self._changed:
            while True:
                if self._cancelled.is_set():
                    raise EpisodeFinished("cancelled")
                if self._error is not None:
                    raise RuntimeError("ROS 2 feedback executor stopped") from self._error
                now = monotonic()
                cutoff = now - self._config.max_feedback_age
                joint = self._joints
                frames = self._images
                joint_ready = joint is not None and joint[1] >= cutoff and joint[1] > after
                image_ready = not images or (frames is not None and frames[2] >= cutoff)
                if joint_ready and image_ready:
                    return Observation(
                        joint[0],
                        joint[1],
                        frames[0].copy() if images else {},
                        self._grippers.copy(),
                        (
                            {camera: depth.copy() for camera, depth in frames[1].items()}
                            if images
                            else {}
                        ),
                    )
                if now >= deadline:
                    missing = []
                    if not joint_ready:
                        missing.append(f"joint feedback on {self._config.joint_state_topic}")
                    if not image_ready:
                        expected = f"synchronized RGB on {dict(self._config.cameras)}"
                        if self._config.depth_cameras:
                            expected += f" and depth on {dict(self._config.depth_cameras)}"
                        missing.append(expected)
                    raise TimeoutError("timed out waiting for " + " and ".join(missing))
                self._changed.wait(deadline - now)

    def wake(self) -> None:
        with self._changed:
            self._changed.notify_all()

    def close(self) -> None:
        self._resources.close()
        self._thread.join()


class RosJointPublisher:
    """Publish arm and gripper commands over ROS 2 topics.

    Keeps the latest joint feedback alongside the publication transport.
    """

    def __init__(
        self,
        arm_cmd_topic: str,
        gripper_cmd_topic: str,
        joint_state_topic: str = "/right_arm/joint_states",
        gripper_offset: float = GRIPPER_CMD_OFFSET,
        gripper_effort: float = GRIPPER_CMD_EFFORT,
        gripper_velocity: float = GRIPPER_CMD_VELOCITY,
        canfd_follow: bool = True,
        joint_names: Sequence[str] = RIGHT_ARM_JOINT_NAMES,
    ) -> None:
        try:
            import rclpy
            from data_msgs.msg import Gripper
            from rm_ros_interfaces.msg import Jointposcustom
            from sensor_msgs.msg import JointState
        except ImportError as exc:
            raise RuntimeError(
                f"ROS 2 environment unavailable ({exc}); "
                "source a ROS 2 setup that provides data_msgs and rm_ros_interfaces"
            ) from exc
        self._rclpy = rclpy
        self._JointMsg = Jointposcustom
        self._GripperMsg = Gripper
        self._gripper_offset = float(gripper_offset)
        self._gripper_effort = float(gripper_effort)
        self._gripper_velocity = float(gripper_velocity)
        self._canfd_follow = bool(canfd_follow)
        self._joint_names = tuple(joint_names)
        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node("pyrualean_realman_publisher")
        self._arm_pub = self._node.create_publisher(Jointposcustom, arm_cmd_topic, 10)
        self._grip_pub = self._node.create_publisher(Gripper, gripper_cmd_topic, 10)
        # Latest robot joints, written by the joint_states callback.
        self._joint_lock = Lock()
        self._actual_right = None
        self._joint_sub = self._node.create_subscription(
            JointState, joint_state_topic, self._joint_states_callback, 10
        )
        # ROS 2 callbacks need a spinning executor; run it in a daemon thread.
        self._spin_thread = Thread(target=rclpy.spin, args=(self._node,), daemon=True)
        self._spin_thread.start()

    def _joint_states_callback(self, msg: Any) -> None:
        """Extract the six right-arm joints by name, else the first positions."""
        positions = [float(value) for value in msg.position]
        if len(positions) < len(self._joint_names):
            return
        names = list(msg.name)
        if names and len(names) == len(msg.position):
            by_name = dict(zip(names, positions, strict=True))
            if all(name in by_name for name in self._joint_names):
                right = np.array([by_name[name] for name in self._joint_names], dtype=np.float64)
            else:
                right = np.array(positions[: len(self._joint_names)], dtype=np.float64)
        else:
            right = np.array(positions[: len(self._joint_names)], dtype=np.float64)
        with self._joint_lock:
            self._actual_right = right



    def publish_command(self, q6: np.ndarray, gripper: float | None = None) -> None:
        """Publish one arm frame and optionally a gripper distance.

        A None gripper value skips the gripper and keeps its last command.
        """
        self._publish_arm(q6)
        if gripper is not None:
            self._publish_gripper(gripper)

    def _publish_arm(self, q6: np.ndarray) -> None:
        joint_msg = self._JointMsg()
        joint_msg.joint = [float(v) for v in q6]
        joint_msg.follow = self._canfd_follow
        joint_msg.expand = 0.0
        joint_msg.dof = 6
        joint_msg.trajectory_mode = 0
        joint_msg.radio = 0
        self._arm_pub.publish(joint_msg)

    def _publish_gripper(self, distance: float) -> None:
        """Offset the raw distance and clamp it to [0, GRIPPER_STROKE_M]."""
        msg = self._GripperMsg()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.header.frame_id = "gripper_link"
        msg.distance = float(
            np.clip(distance - self._gripper_offset, 0.0, GRIPPER_STROKE_M)
        )
        msg.enable = True
        msg.effort = self._gripper_effort
        msg.velocity = self._gripper_velocity
        msg.set_zero = False
        self._grip_pub.publish(msg)

    def destroy(self) -> None:
        """Shutdown first so the spin thread exits, then destroy the node."""
        if self._rclpy.ok():
            self._rclpy.shutdown()
        self._node.destroy_node()


class TcpJointPublisher:
    """Use the deployment SDK's exact arm message type and gripper encoding."""

    def __init__(self, config: RosConfig) -> None:
        self._publisher = RosJointPublisher(
            arm_cmd_topic=config.arm_cmd_topic,
            gripper_cmd_topic=config.gripper_right_cmd_topic,
            joint_state_topic=config.joint_state_topic,
            gripper_offset=config.gripper_offset,
            gripper_effort=config.gripper_effort,
            gripper_velocity=config.gripper_velocity,
            canfd_follow=config.canfd_follow,
            joint_names=config.joint_names,
        )

    def joints(self, q6: Sequence[float], extra_joints: Sequence[float] = ()) -> None:
        if extra_joints:
            raise ValueError("realMan has no joints besides the six right-arm joints")
        self._publisher._publish_arm(np.asarray(q6, dtype=np.float64))

    def gripper(self, arm: str, value: float) -> None:
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
        self._publisher._publish_gripper(value)

    def close(self) -> None:
        self._publisher.destroy()


class RealManEnv:
    """Own one ROS feedback session and its optional command publisher."""

    def __init__(self, config: RosConfig, *, execute: bool, publish_rate: float) -> None:
        if not isfinite(publish_rate) or publish_rate <= 0:
            raise ValueError("publish rate must be positive")
        self._cancelled = Event()
        self._period = 1.0 / publish_rate
        self.published = 0
        with ExitStack() as resources:
            self._source = TcpObservationSource(config, self._cancelled)
            resources.callback(self._source.close)
            self._publisher = TcpJointPublisher(config) if execute else None
            if self._publisher is not None:
                resources.callback(self._publisher.close)
            self._resources = resources.pop_all()

    @property
    def execute(self) -> bool:
        return self._publisher is not None

    def read(self, **kwargs: Any) -> Observation:
        return self._source.read(**kwargs)

    def send_joints(
        self, path: Sequence[Sequence[float]], extra_joints: Sequence[float] = ()
    ) -> float | None:
        if not len(path):
            return None
        if extra_joints:
            raise ValueError("realMan has no joints besides the six right-arm joints")
        sent_at = None
        for index, q6 in enumerate(path):
            if index:
                self._cancelled.wait(self._period)
            self._live_publisher().joints(q6, extra_joints)
            self.published += 1
            sent_at = monotonic()
        return sent_at

    def send_gripper(self, arm: str, value: float) -> None:
        self._live_publisher().gripper(arm, value)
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
