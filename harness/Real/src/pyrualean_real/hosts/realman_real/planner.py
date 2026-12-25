"""Blocking commands for the right RM65-B via the official ROS 2 rm_driver."""
from math import isfinite
from queue import Empty, Queue
from threading import Event, Lock
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation

from pyrualean._backend import EpisodeFinished
from .motion import GRIPPER_STROKE_M, rigid
from .native.env import TcpObservationSource
from .native.kinematics import T_WORLD_FROM_ARM

BASE_FROM_NATIVE = np.linalg.inv(T_WORLD_FROM_ARM["right"])
PREFIX = "/right_arm/rm_driver/"
WORK = "get_curr_workFrame"
TOOL = "get_current_tool_frame"
STATE = "get_current_arm_state"


def command(msg, target, speed):
    msg.speed = speed
    msg.trajectory_connect = 0
    msg.block = True
    if hasattr(msg, "joint"):
        msg.dof = 6
        msg.joint = target.tolist()
    else:
        tcp = BASE_FROM_NATIVE @ rigid(target)
        p, r = msg.pose.position, msg.pose.orientation
        p.x, p.y, p.z = tcp[:3, 3].tolist()
        r.x, r.y, r.z, r.w = Rotation.from_matrix(tcp[:3, :3]).as_quat().tolist()
    return msg


class PlannerEnv:
    def __init__(self, ros, *, execute, speed_percent, timeout_s, work_frame, tool_frame):
        if type(speed_percent) is not int or not 1 <= speed_percent <= 100:
            raise ValueError("invalid RealMan speed_percent")
        if not isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("invalid RealMan timeout_s")
        self.speed, self.timeout = speed_percent, timeout_s
        self.frames = {WORK: work_frame, TOOL: tool_frame}
        self.ros, self.execute = ros, execute
        self.published = 0
        self.cancelled = Event()
        self.lock = Lock()
        self.source = TcpObservationSource(ros, self.cancelled)
        self.read = self.source.read
        if execute:
            try:
                self._connect(self.source._node)
            except BaseException:
                self.close()
                raise

    def _connect(self, node):
        from data_msgs.msg import Gripper
        from rm_ros_interfaces.msg import Armstate, Movej, Movel
        from std_msgs.msg import Bool, Empty as Trigger, String

        self.node = node
        self.types = {"movel": Movel, "movej": Movej, "move_stop": Trigger,
                      WORK: Trigger, TOOL: Trigger, STATE: Trigger}
        self.pubs, self.replies = {}, {}
        for name, cls in self.types.items():
            self.pubs[name] = node.create_publisher(cls, PREFIX+name+"_cmd", 1)
            reply = self.replies[name] = Queue()
            result = {STATE: Armstate, WORK: String, TOOL: String}.get(name, Bool)
            node.create_subscription(result, PREFIX+name+"_result", reply.put_nowait, 1)
        self.gripper = Gripper
        self.grip_pub = node.create_publisher(Gripper, self.ros.gripper_right_cmd_topic, 1)

    def _check(self):
        if not self.execute or self.cancelled.is_set():
            raise EpisodeFinished("RealMan publication disabled or cancelled")

    def _ready(self, *names):
        deadline = monotonic() + self.ros.wait_timeout
        while True:
            self._check()
            # Check joint and Cartesian topics for other active control clients.
            # Fail closed if a second session owns either of them.
            for motion in ("movej", "movel"):
                if self.node.count_publishers(PREFIX+motion+"_cmd") > 1:
                    raise RuntimeError(f"another RealMan {motion} publisher is active")
            for name in names:
                if name == "gripper":
                    if self.grip_pub.get_subscription_count() == 0:
                        break
                elif (not self.pubs[name].get_subscription_count()
                      or self.node.count_publishers(PREFIX+name+"_result") != 1):
                    break
            else:
                return
            if monotonic() >= deadline:
                raise TimeoutError(f"RealMan driver unavailable or ambiguous: {name}")
            self.cancelled.wait(.02)

    def _request(self, name, msg, monitor=None):
        # rm_driver returns no command ID. Only one client may control this arm.
        replies = self.replies[name]
        while not replies.empty():
            replies.get_nowait()
        if name != "move_stop":
            self._check()
        sent = monotonic()
        deadline = sent + (self.timeout if monitor else self.ros.wait_timeout)
        if monitor:
            self.published += 1
        self.pubs[name].publish(msg)
        after = sent
        while (remaining := deadline-monotonic()) > 0:
            if name != "move_stop":
                self._check()
            try:
                return replies.get(timeout=0 if monitor else min(.05, remaining))
            except Empty:
                if monitor:
                    obs = self.read(images=False, after=after,
                                    timeout=min(self.ros.max_feedback_age, remaining))
                    if not after < obs.joint_received_at <= deadline:
                        raise RuntimeError("stale RealMan joint feedback")
                    after = obs.joint_received_at
                    monitor(obs, sent)
        raise TimeoutError(f"RealMan {name} result timeout")

    def verify(self, kind, kin, seed, tolerance, *, grip=False):
        self._ready(kind, "move_stop", WORK, TOOL, STATE, *(["gripper"] if grip else []))
        for name, expected in self.frames.items():
            actual = self._request(name, self.types[name]()).data
            if actual != expected:
                raise RuntimeError(f"{name}: expected {expected}, got {actual}")
        state = self._request(STATE, self.types[STATE]())
        q = np.asarray(state.joint, float)
        if (state.err or state.dof != 6 or q.shape != (6,) or not np.isfinite(q).all()
                or np.max(abs(q-seed)) > tolerance):
            raise RuntimeError(f"RealMan arm state mismatch or error {state.err}")
        tcp = BASE_FROM_NATIVE @ rigid(kin.forward("right", q))
        p, r = state.pose.position, state.pose.orientation
        delta = np.linalg.norm(tcp[:3, 3] - [p.x, p.y, p.z])
        angle = (Rotation.from_matrix(tcp[:3, :3]).inv()
                 * Rotation.from_quat([r.x, r.y, r.z, r.w])).magnitude()
        if not (delta <= .005 and angle <= np.deg2rad(2)):
            raise RuntimeError("controller TCP disagrees with right arm FK")

    def move(self, kind, target, monitor, settle):
        self._check()
        msg = command(self.types[kind](), target, self.speed)
        with self.lock:
            self._check()
            try:
                if not self._request(kind, msg, monitor).data:
                    raise RuntimeError(f"RealMan {kind} failed")
                settle(monotonic())
            except BaseException as exc:
                self.cancel()
                try:
                    if not self._request("move_stop", self.types["move_stop"]()).data:
                        raise RuntimeError("driver rejected stop")
                except Exception as stop:
                    raise RuntimeError(f"{exc}, RealMan stop unconfirmed: {stop}") from exc
                raise

    def send_gripper(self, arm, value):
        if arm != "right" or not 0 <= value <= GRIPPER_STROKE_M:
            raise ValueError("invalid right gripper command")
        self._ready("gripper")
        msg = self.gripper()
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.header.frame_id = "gripper_link"
        msg.distance = float(np.clip(value-self.ros.gripper_offset, 0., GRIPPER_STROKE_M))
        msg.enable, msg.set_zero = True, False
        msg.effort, msg.velocity = float(self.ros.gripper_effort), float(self.ros.gripper_velocity)
        self._check()
        self.grip_pub.publish(msg)
        self.published += 1

    def cancel(self):
        self.cancelled.set()
        self.source.wake()

    def close(self):
        self.cancel()
        with self.lock:
            self.source.close()
