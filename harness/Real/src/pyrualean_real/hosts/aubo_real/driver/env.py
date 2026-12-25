"""aubo RPC/RTDE/ROS 2 feedback, synchronization and command transport.

Feedback combines RTDE actual joints, the wrist fisheye camera and the gripper
distance over ROS 2; all three streams are time-matched within ``sync_slop``.
Commands use the AUBO RPC ``moveJoint`` blocking interface and the gripper ROS
topic. 
"""

from __future__ import annotations

import argparse
import time
from collections import deque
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
_RGB_TOPICS = tuple(
    (name, topic) for name, topic in CAMERA_TOPICS.items() if not name.endswith("depth")
)
_DEPTH_TOPICS = tuple(
    (depth_camera_name(name), topic)
    for name, topic in CAMERA_TOPICS.items()
    if name.endswith("depth")
)

#: Hard upper bound of the three-way feedback time gate (seconds).
MAX_SYNC_DELTA_S = 0.02

# Gripper command defaults measured on the AUBO C5 + Pika gripper hardware.
GRIPPER_CMD_OFFSET = 0.0
GRIPPER_CMD_EFFORT = 0.0
GRIPPER_CMD_VELOCITY = 0.0
GRIPPER_MIN_DIST = 0.0
GRIPPER_MAX_DIST = GRIPPER_STROKE_M

_IMG_ENCODING_CHANNELS = {
    "bgr8": 3,
    "rgb8": 3,
    "bgra8": 4,
    "rgba8": 4,
    "mono8": 1,
}


def _decode_rgb_message(message: Any) -> np.ndarray:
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
    """AUBO RPC/RTDE connection, ROS topics and feedback synchronization."""

    robot_ip: str = "192.168.1.100"
    rpc_port: int = 30004
    rtde_port: int = 30010
    expected_robot_type: str = "aubo_C5"
    expected_robot_subtype: str = "10"
    joint_buffer_size: int = 400
    cameras: tuple[tuple[str, str], ...] = _RGB_TOPICS
    depth_cameras: tuple[tuple[str, str], ...] = _DEPTH_TOPICS
    gripper_state_topic: str = "/gripper/data"
    gripper_cmd_topic: str = "/gripper/ctrl"
    gripper_offset: float = GRIPPER_CMD_OFFSET
    movej_acc: float = 3.0
    movej_vel: float = 1.0
    movej_blend: float = 0.0
    sync_slop: float = 0.02
    wait_timeout: float = 5.0
    max_feedback_age: float = 0.6

    def __post_init__(self) -> None:
        if not isinstance(self.robot_ip, str) or not self.robot_ip:
            raise ValueError("--robot-ip must be a non-empty host name or address")
        if not isinstance(self.rpc_port, int) or not 0 < self.rpc_port <= 65535:
            raise ValueError("--rpc-port must be between 1 and 65535")
        if not isinstance(self.rtde_port, int) or not 0 < self.rtde_port <= 65535:
            raise ValueError("--rtde-port must be between 1 and 65535")
        if not isinstance(self.expected_robot_type, str) or not self.expected_robot_type:
            raise ValueError("--expected-robot-type must be a non-empty string")
        if not isinstance(self.expected_robot_subtype, str) or not self.expected_robot_subtype:
            raise ValueError("--expected-robot-subtype must be a non-empty string")
        if not isinstance(self.joint_buffer_size, int) or self.joint_buffer_size < 2:
            raise ValueError("--joint-buffer-size must be at least 2")
        if not self.cameras or len(dict(self.cameras)) != len(self.cameras):
            raise ValueError("select one distinct camera")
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
        if not isinstance(self.gripper_state_topic, str) or not self.gripper_state_topic:
            raise ValueError("--gripper-state-topic must be non-empty")
        if not isinstance(self.gripper_cmd_topic, str) or not self.gripper_cmd_topic:
            raise ValueError("--gripper-cmd-topic must be non-empty")
        timings = (self.sync_slop, self.wait_timeout, self.max_feedback_age)
        if not all(isfinite(value) and value > 0 for value in timings):
            raise ValueError("sync slop, wait timeout and feedback age must be positive")
        if self.sync_slop > MAX_SYNC_DELTA_S:
            raise ValueError(
                f"--sync-slop must be in (0, {MAX_SYNC_DELTA_S:.3f}] seconds"
            )
        if not isfinite(self.gripper_offset):
            raise ValueError("gripper offset must be finite")
        motion = (self.movej_acc, self.movej_vel, self.movej_blend)
        if not all(isfinite(value) for value in motion):
            raise ValueError("movej acceleration, velocity and blend must be finite")
        if self.movej_acc <= 0.0 or self.movej_vel <= 0.0:
            raise ValueError("movej acceleration and velocity must be positive")
        if self.movej_blend < 0.0:
            raise ValueError("movej blend must be non-negative")


def _add_option(group: Any, name: str, **kwargs: Any) -> None:
    """Register ``--field-name`` and accept the source script's ``--field_name`` too."""
    dashed = "--" + name.replace("_", "-")
    underscored = "--" + name
    options = (dashed,) if dashed == underscored else (dashed, underscored)
    group.add_argument(*options, dest=name, **kwargs)


def add_ros_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("aubo RPC/RTDE feedback and ROS topics")
    _add_option(
        group,
        "robot_ip",
        default=RosConfig.robot_ip,
        help="AUBO controller address (default: 192.168.1.100)",
    )
    _add_option(group, "rpc_port", type=int, default=RosConfig.rpc_port)
    _add_option(group, "rtde_port", type=int, default=RosConfig.rtde_port)
    _add_option(
        group,
        "expected_robot_type",
        default=RosConfig.expected_robot_type,
        help="expected controller robot type (default: aubo_C5)",
    )
    _add_option(
        group,
        "expected_robot_subtype",
        default=RosConfig.expected_robot_subtype,
        help="expected controller robot subtype (default: 10)",
    )
    _add_option(
        group,
        "joint_buffer_size",
        type=int,
        default=RosConfig.joint_buffer_size,
        help="RTDE joint ring-buffer length (default: 400)",
    )
    group.add_argument("--cameras", nargs="+", choices=CAMERAS, default=CAMERAS)
    group.add_argument(
        "--cam-topics", nargs="+", metavar="TOPIC", help="ROS topics in the same order as --cameras"
    )
    for name in ("gripper_state_topic", "gripper_cmd_topic"):
        _add_option(group, name, default=getattr(RosConfig, name))
    for name in (
        "sync_slop",
        "wait_timeout",
        "max_feedback_age",
        "gripper_offset",
        "movej_acc",
        "movej_vel",
        "movej_blend",
    ):
        _add_option(group, name, type=float, default=getattr(RosConfig, name))


def ros_config(args: argparse.Namespace) -> RosConfig:
    topics = args.cam_topics or [CAMERA_TOPICS[camera] for camera in args.cameras]
    if len(topics) != len(args.cameras):
        raise ValueError("--cam-topics must contain one topic per selected camera")
    return RosConfig(
        cameras=tuple(zip(args.cameras, topics, strict=True)),
        **{
            field.name: getattr(args, field.name)
            for field in fields(RosConfig)
            if field.name not in {"cameras", "depth_cameras"}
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


class TimestampedJointBuffer:
    """Thread-safe RTDE joint ring buffer keyed by wall-clock source time."""

    def __init__(self, maxlen: int = 400) -> None:
        if maxlen < 2:
            raise ValueError("joint_buffer_size must be at least 2")
        self._samples: deque[tuple[int, np.ndarray]] = deque(maxlen=int(maxlen))
        self._lock = Lock()

    def add(self, stamp_ns: int, joints6: Any) -> bool:
        joints = np.asarray(joints6, dtype=np.float64)
        if joints.size < 6 or not np.all(np.isfinite(joints[:6])):
            return False
        with self._lock:
            self._samples.append((int(stamp_ns), joints[:6].copy()))
        return True

    def latest_sample(self) -> tuple[int, np.ndarray] | None:
        with self._lock:
            if not self._samples:
                return None
            stamp_ns, joints6 = self._samples[-1]
            return stamp_ns, joints6.copy()

    def latest(self) -> np.ndarray | None:
        sample = self.latest_sample()
        return sample[1] if sample is not None else None

    def match(
        self, image_stamp_ns: int, gripper_stamp_ns: int, max_delta_s: float
    ) -> tuple[np.ndarray | None, dict[str, float] | None, str | None]:
        """Pick the joint sample closest to the image/gripper pair and verify all gates."""
        image_stamp_ns = int(image_stamp_ns)
        gripper_stamp_ns = int(gripper_stamp_ns)
        limit_ns = int(float(max_delta_s) * 1e9)
        if image_stamp_ns <= 0 or gripper_stamp_ns <= 0:
            return None, None, "image or gripper header.stamp is invalid"

        image_gripper_ns = abs(image_stamp_ns - gripper_stamp_ns)
        if image_gripper_ns > limit_ns:
            deltas = {
                "image_gripper_s": image_gripper_ns / 1e9,
                "image_joint_s": float("inf"),
                "gripper_joint_s": float("inf"),
                "max_s": image_gripper_ns / 1e9,
            }
            return None, deltas, "image-gripper skew exceeds the sync gate"

        with self._lock:
            samples = list(self._samples)
        if not samples:
            return None, None, "no RTDE joint samples yet"

        joint_stamp_ns, joints6 = min(
            samples,
            key=lambda sample: max(
                abs(sample[0] - image_stamp_ns),
                abs(sample[0] - gripper_stamp_ns),
            ),
        )
        image_joint_ns = abs(image_stamp_ns - joint_stamp_ns)
        gripper_joint_ns = abs(gripper_stamp_ns - joint_stamp_ns)
        max_ns = max(image_gripper_ns, image_joint_ns, gripper_joint_ns)
        deltas = {
            "image_gripper_s": image_gripper_ns / 1e9,
            "image_joint_s": image_joint_ns / 1e9,
            "gripper_joint_s": gripper_joint_ns / 1e9,
            "max_s": max_ns / 1e9,
            "joint_stamp_ns": joint_stamp_ns,
        }
        if max_ns > limit_ns:
            return None, deltas, "no joint sample satisfies the sync gate"
        return joints6.copy(), deltas, None


class TcpObservationSource:
    """Cache synchronized RGB/depth frames, gripper and RTDE joints."""

    def __init__(self, config: RosConfig, cancelled: Event) -> None:
        try:
            import pyaubo_sdk
            import rclpy
            from data_msgs.msg import Gripper
            from message_filters import ApproximateTimeSynchronizer, Subscriber
            from rclpy.context import Context
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import (
                HistoryPolicy,
                QoSProfile,
                ReliabilityPolicy,
            )
            from sensor_msgs.msg import Image
        except ImportError as exc:
            raise RuntimeError(
                f"AUBO/ROS 2 environment unavailable ({exc}); source a ROS 2 setup "
                "that provides data_msgs and install pyaubo_sdk"
            ) from exc

        self._config = config
        self._cancelled = cancelled
        self._changed = Condition()
        self._joint_samples = TimestampedJointBuffer(config.joint_buffer_size)
        self._controller_offset_candidates_ns: deque[int] = deque(maxlen=1000)
        self._last_controller_timestamp_s: float | None = None
        self._joint_stamp_mode: str | None = None
        self._latest_joints: tuple[tuple[float, ...], float] | None = None
        self._synced: (
            tuple[tuple[float, ...], dict[str, Any], dict[str, Any], float] | None
        ) = None
        self._grippers: dict[str, tuple[float, float]] = {}
        self._error: Exception | None = None
        self._last_warn_at = 0.0

        sensor_qos = QoSProfile(
            depth=100,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
        )
        state_qos = QoSProfile(
            depth=100,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )
        with ExitStack() as resources:
            context = Context()
            rclpy.init(args=[], context=context)
            resources.callback(context.try_shutdown)
            self._node = rclpy.create_node("pyrualean_aubo_feedback", context=context)
            resources.callback(self._node.destroy_node)
            self._image_subs = [
                Subscriber(self._node, Image, topic, qos_profile=sensor_qos)
                for _, topic in config.cameras
            ]
            self._depth_subs = [
                Subscriber(self._node, Image, topic, qos_profile=sensor_qos)
                for _, topic in config.depth_cameras
            ]
            gripper_sub = Subscriber(
                self._node, Gripper, config.gripper_state_topic, qos_profile=state_qos
            )
            self._sync = ApproximateTimeSynchronizer(
                [*self._image_subs, *self._depth_subs, gripper_sub],
                queue_size=10,
                slop=config.sync_slop,
            )
            self._sync.registerCallback(self._on_synced)
            self._rtde = pyaubo_sdk.RtdeClient()
            self._rtde.connect(config.robot_ip, config.rtde_port)
            self._rtde_topic = None
            resources.callback(self._disconnect_rtde)
            self._rtde.login("aubo", "123456")
            self._rtde_topic = self._rtde.setTopic(
                False, ["timestamp", "R1_actual_q"], 100, 0
            )
            self._rtde.subscribe(self._rtde_topic, self._rtde_callback)
            executor = SingleThreadedExecutor(context=context)
            resources.callback(executor.shutdown)
            executor.add_node(self._node)
            self._thread = Thread(target=self._spin, args=(executor,), daemon=True)
            self._thread.start()
            self._resources = resources.pop_all()

    def _warn(self, message: str) -> None:
        now = monotonic()
        if now - self._last_warn_at >= 2.0:
            self._last_warn_at = now
            self._node.get_logger().warning(message)

    def _spin(self, executor: Any) -> None:
        try:
            executor.spin()
        except Exception as exc:  # noqa: BLE001 - surfaced by read()
            with self._changed:
                self._error = exc
                self._changed.notify_all()

    def _disconnect_rtde(self) -> None:
        try:
            if self._rtde_topic is not None:
                self._rtde.removeTopic(False, self._rtde_topic)
            self._rtde.disconnect()
        except Exception:  # noqa: BLE001 - best effort during shutdown
            pass

    def _rtde_callback(self, parser: Any) -> None:
        """RTDE actual joints; prefer the controller timestamp when finite."""
        try:
            receive_stamp_ns = int(self._node.get_clock().now().nanoseconds)
            controller_timestamp_s = float(parser.popDouble())
            q = np.asarray(parser.popVectorDouble(), dtype=np.float64)
            if q.size < 6 or not np.all(np.isfinite(q[:6])):
                return
            receive_mono = monotonic()

            if isfinite(controller_timestamp_s) and controller_timestamp_s >= 0.0:
                # A controller restart rewinds its uptime, so re-estimate the clock offset.
                if (
                    self._last_controller_timestamp_s is not None
                    and controller_timestamp_s < self._last_controller_timestamp_s
                ):
                    self._controller_offset_candidates_ns.clear()
                self._last_controller_timestamp_s = controller_timestamp_s
                controller_stamp_ns = int(round(controller_timestamp_s * 1e9))
                self._controller_offset_candidates_ns.append(
                    receive_stamp_ns - controller_stamp_ns
                )
                clock_offset_ns = min(self._controller_offset_candidates_ns)
                stamp_ns = min(receive_stamp_ns, controller_stamp_ns + clock_offset_ns)
                if self._joint_stamp_mode != "controller":
                    self._joint_stamp_mode = "controller"
                    self._node.get_logger().info(
                        "RTDE joint timestamps: using controller source timestamp"
                    )
            else:
                # The field C5 controller reports NaN here; receive time is the fallback.
                stamp_ns = receive_stamp_ns
                if self._joint_stamp_mode != "receive":
                    self._joint_stamp_mode = "receive"
                    self._node.get_logger().warning(
                        "RTDE controller timestamp invalid; joint sync falls back to "
                        "callback receive time"
                    )
            self._joint_samples.add(stamp_ns, q[:6])
            with self._changed:
                self._latest_joints = (
                    tuple(float(value) for value in q[:6]),
                    receive_mono,
                )
                self._changed.notify_all()
        except Exception as exc:  # noqa: BLE001 - a bad packet must not stop feedback
            self._warn(f"RTDE joint parse failed: {exc}")

    @staticmethod
    def _message_stamp_ns(message: Any) -> int:
        stamp = message.header.stamp
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    def _on_synced(self, *messages: Any) -> None:
        """Synchronized wrist image(s)/depth + gripper, matched to an RTDE joint sample."""
        try:
            *stream_msgs, gripper_msg = messages
            rgb_count = len(self._config.cameras)
            image_msgs = stream_msgs[:rgb_count]
            depth_msgs = stream_msgs[rgb_count:]
            image_stamp_ns = self._message_stamp_ns(image_msgs[0])
            gripper_stamp_ns = self._message_stamp_ns(gripper_msg)
            joints6, deltas, sync_error = self._joint_samples.match(
                image_stamp_ns, gripper_stamp_ns, self._config.sync_slop
            )
            if joints6 is None:
                detail = ""
                if deltas is not None:
                    detail = (
                        f" image-gripper={deltas['image_gripper_s'] * 1000:.2f}ms, "
                        f"image-joint={deltas['image_joint_s'] * 1000:.2f}ms, "
                        f"gripper-joint={deltas['gripper_joint_s'] * 1000:.2f}ms"
                    )
                self._warn(
                    f"dropped unsynchronized observation: {sync_error};{detail} "
                    f"gate={self._config.sync_slop * 1000:.1f}ms"
                )
                return

            rgb = {
                camera: _decode_rgb_message(message)
                for (camera, _), message in zip(
                    self._config.cameras, image_msgs, strict=True
                )
            }
            depths = {
                camera: decode_depth_message(message)
                for (camera, _), message in zip(
                    self._config.depth_cameras, depth_msgs, strict=True
                )
            }
            distance = float(gripper_msg.distance)
            now = monotonic()
            with self._changed:
                self._synced = (
                    tuple(float(value) for value in joints6),
                    rgb,
                    depths,
                    now,
                )
                if isfinite(distance):
                    self._grippers["right"] = distance, now
                self._changed.notify_all()
        except Exception as exc:  # noqa: BLE001 - a dropped frame must not stop feedback
            self._warn(f"synchronized observation failed: {exc}")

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
                if images:
                    synced = self._synced
                    ready = (
                        synced is not None and synced[3] >= cutoff and synced[3] > after
                    )
                    if ready:
                        return Observation(
                            synced[0],
                            synced[3],
                            {camera: image.copy() for camera, image in synced[1].items()},
                            self._grippers.copy(),
                            {
                                camera: depth.copy()
                                for camera, depth in synced[2].items()
                            },
                        )
                    missing = (
                        "synchronized RGB on "
                        f"{dict(self._config.cameras)} with gripper and RTDE joints"
                    )
                    if self._config.depth_cameras:
                        missing += f" and depth on {dict(self._config.depth_cameras)}"
                else:
                    latest = self._latest_joints
                    ready = (
                        latest is not None and latest[1] >= cutoff and latest[1] > after
                    )
                    if ready:
                        return Observation(latest[0], latest[1], {}, self._grippers.copy())
                    missing = f"RTDE joint feedback on {self._config.robot_ip}"
                if now >= deadline:
                    raise TimeoutError("timed out waiting for " + missing)
                self._changed.wait(deadline - now)

    def wake(self) -> None:
        with self._changed:
            self._changed.notify_all()

    def close(self) -> None:
        self._resources.close()
        self._thread.join()


class RosJointPublisher:
    """Publish arm commands over AUBO RPC ``moveJoint`` and gripper commands over ROS 2."""

    def __init__(
        self,
        robot_ip: str = RosConfig.robot_ip,
        rpc_port: int = RosConfig.rpc_port,
        expected_robot_type: str = RosConfig.expected_robot_type,
        expected_robot_subtype: str = RosConfig.expected_robot_subtype,
        gripper_cmd_topic: str = RosConfig.gripper_cmd_topic,
        *,
        gripper_offset: float = GRIPPER_CMD_OFFSET,
        movej_acc: float = 3.0,
        movej_vel: float = 1.0,
        movej_blend: float = 0.0,
    ) -> None:
        try:
            import pyaubo_sdk
            import rclpy
            from data_msgs.msg import Gripper
        except ImportError as exc:
            raise RuntimeError(
                f"aubo/ROS 2 environment unavailable ({exc}); source a ROS 2 setup "
                "that provides data_msgs and install pyaubo_sdk"
            ) from exc
        self._rclpy = rclpy
        self._GripperMsg = Gripper
        self._gripper_offset = float(gripper_offset)
        self._movej_acc = float(movej_acc)
        self._movej_vel = float(movej_vel)
        self._movej_blend = float(movej_blend)
        self._last_warn_at = 0.0

        self._rpc_client = pyaubo_sdk.RpcClient()
        self._rpc_client.setRequestTimeout(1000)
        self._rpc_client.connect(robot_ip, int(rpc_port))
        if not self._rpc_client.hasConnected():
            raise RuntimeError(f"RPC connection failed: {robot_ip}:{rpc_port}")
        self._rpc_client.login("aubo", "123456")
        robot_names = self._rpc_client.getRobotNames()
        if not robot_names:
            raise RuntimeError("controller returned no robot name")
        self._robot_name = robot_names[0]
        self._robot_interface = self._rpc_client.getRobotInterface(self._robot_name)
        robot_config = self._robot_interface.getRobotConfig()
        robot_type = str(robot_config.getRobotType())
        robot_subtype = str(robot_config.getRobotSubType())
        if (
            robot_type != expected_robot_type
            or robot_subtype != expected_robot_subtype
        ):
            raise RuntimeError(
                f"robot model mismatch: controller={robot_type}_{robot_subtype}, "
                f"expected={expected_robot_type}_{expected_robot_subtype}"
            )
        self._mc = self._robot_interface.getMotionControl()
        self._mc.setSpeedFraction(0.75)

        if not rclpy.ok():
            rclpy.init()
        self._node = rclpy.create_node("pyrualean_aubo_publisher")
        self._gripper_pub = self._node.create_publisher(Gripper, gripper_cmd_topic, 10)
        # ROS 2 callbacks need a spinning executor; run it in a daemon thread.
        self._spin_thread = Thread(target=rclpy.spin, args=(self._node,), daemon=True)
        self._spin_thread.start()

    def _warn(self, message: str) -> None:
        now = monotonic()
        if now - self._last_warn_at >= 2.0:
            self._last_warn_at = now
            self._node.get_logger().warning(message)

    def publish_movej(self, joints6: Any, gripper_dist: float | None = None) -> None:
        """Blocking moveJoint of six joints; optionally publish a gripper distance."""
        q = [float(value) for value in joints6]
        if len(q) != 6 or not all(isfinite(value) for value in q):
            raise ValueError("moveJoint needs six finite joint positions")
        ret = self._mc.moveJoint(
            q, self._movej_acc, self._movej_vel, self._movej_blend, 0.0
        )
        if ret != 0:
            # Previous command still executing (BUSY) or queue full: retry once briefly.
            time.sleep(0.005)
            ret = self._mc.moveJoint(
                q, self._movej_acc, self._movej_vel, self._movej_blend, 0.0
            )
        if ret != 0:
            self._warn(f"moveJoint failed with code: {ret}")
        else:
            self.wait_arrival()
        if gripper_dist is not None:
            self.publish_gripper_command(gripper_dist)

    def publish_command(self, q6: Any, gripper: float | None = None) -> None:
        """Publish one arm frame and optionally a gripper distance."""
        self.publish_movej(q6, gripper)

    def publish_gripper_command(self, distance: float) -> None:
        """Publish a gripper command on the configured ROS topic."""
        msg = self._GripperMsg()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.header.frame_id = "gripper_base_link"
        msg.distance = float(
            max(
                GRIPPER_MIN_DIST,
                min(GRIPPER_MAX_DIST, float(distance) + self._gripper_offset),
            )
        )
        msg.enable = True
        msg.effort = GRIPPER_CMD_EFFORT
        msg.velocity = GRIPPER_CMD_VELOCITY
        msg.set_zero = False
        self._gripper_pub.publish(msg)

    def wait_arrival(self) -> int:
        """Block until the current motion command completes; -1 when never started."""
        max_retry_count = 50
        count = 0
        exec_id = self._mc.getExecId()
        while exec_id == -1:
            if count > max_retry_count:
                return -1
            time.sleep(0.01)
            count += 1
            exec_id = self._mc.getExecId()
        while self._mc.getExecId() != -1:
            time.sleep(0.01)
        return 0

    def destroy(self) -> None:
        """Disconnect RPC and shut down the publisher node."""
        try:
            self._rpc_client.logout()
            self._rpc_client.disconnect()
        except Exception:  # noqa: BLE001 - best effort during shutdown
            pass
        try:
            if self._rclpy.ok():
                self._rclpy.shutdown()
            self._node.destroy_node()
        except Exception:  # noqa: BLE001 - best effort during shutdown
            pass


class TcpJointPublisher:
    """Use the AUBO blocking RPC command interface and gripper encoding."""

    def __init__(self, config: RosConfig) -> None:
        self._publisher = RosJointPublisher(
            robot_ip=config.robot_ip,
            rpc_port=config.rpc_port,
            expected_robot_type=config.expected_robot_type,
            expected_robot_subtype=config.expected_robot_subtype,
            gripper_cmd_topic=config.gripper_cmd_topic,
            gripper_offset=config.gripper_offset,
            movej_acc=config.movej_acc,
            movej_vel=config.movej_vel,
            movej_blend=config.movej_blend,
        )

    def joints(self, q6: Sequence[float], extra_joints: Sequence[float] = ()) -> None:
        if extra_joints:
            raise ValueError("aubo has no joints besides the six right-arm joints")
        self._publisher.publish_movej(q6)

    def gripper(self, arm: str, value: float) -> None:
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
        self._publisher.publish_gripper_command(value)

    def close(self) -> None:
        self._publisher.destroy()


class AuboEnv:
    """Own one RTDE/ROS feedback session and its optional command publisher."""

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
            raise ValueError("aubo has no joints besides the six right-arm joints")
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


__all__ = [
    "AuboEnv",
    "CAMERA_TOPICS",
    "GRIPPER_CMD_EFFORT",
    "GRIPPER_CMD_OFFSET",
    "GRIPPER_CMD_VELOCITY",
    "GRIPPER_MAX_DIST",
    "GRIPPER_MIN_DIST",
    "MAX_SYNC_DELTA_S",
    "Observation",
    "RosConfig",
    "RosJointPublisher",
    "TcpJointPublisher",
    "TcpObservationSource",
    "TimestampedJointBuffer",
    "add_ros_args",
    "ros_config",
]
