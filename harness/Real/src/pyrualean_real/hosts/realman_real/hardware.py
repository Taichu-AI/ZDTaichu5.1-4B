"""RealMan ROS 2 feedback, complete path validation and checked publication."""
import json
from dataclasses import dataclass
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from pyrualean._backend import EpisodeFinished, ToolError
from .motion import GRIPPER_STROKE_M, rigid
from ..real_robot_common import tools
from .native.env import RosConfig
from .planner import PlannerEnv
from .native.kinematics import RealManKinematics


class RightWorkspace:
    """Apply the measured contact limit and reserve space for tilted fingers."""

    def __init__(self, cfg):
        self.box = tools.ArmWorkspace.from_mapping(cfg["workspace"], arms=("right",))
        self.floor = self.box.boxes["right"].lower[2]
        contact = cfg["workspace"].get("right", {}).get("table_contact")
        self.radius = 0.
        if contact is not None:
            self.radius = float(contact["tilt_radius_m"])
            if (not np.isfinite(self.radius) or self.radius <= 0
                    or not self.floor > contact["native_tcp_z_range_m"][1]):
                raise ValueError("invalid RealMan table clearance")

    def check(self, tool, tcp):
        self.box.check(tool, "right", tcp[:3, 3].tolist())
        # +X points along the tool. Project a disk in the finger YZ plane.
        minimum = self.floor + self.radius * np.linalg.norm(tcp[2, 1:3])
        if tcp[2, 3] < minimum:
            raise ToolError(tool, f"tilted gripper requires TCP z >= {minimum:.6f} m")


@dataclass(frozen=True)
class MoveLArrival:
    joint_deg: float = 2.
    position_mm: float = 2.
    orientation_deg: float = 2.
    stable_s: float = .15

    def __post_init__(self):
        if not all(np.isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError("invalid MoveL arrival thresholds")


class Hardware:
    def __init__(self, cfg, execute, limit, *, trace=None):
        self.trace = trace
        self.limit = limit
        self.box = RightWorkspace(cfg)
        self.settings = tools.MotionSettings(**cfg["motion"])
        self.arrival = MoveLArrival(**cfg.get("movel_arrival", {}))
        if self.arrival.stable_s >= self.settings.settle_timeout:
            raise ValueError("MoveL stability window must be shorter than settle_timeout")
        self.seed_tolerance = np.deg2rad(cfg.get("max_seed_error_deg", .5))
        if not 0 < self.seed_tolerance <= self.settings.max_jump_deg:
            raise ValueError("invalid joint feedback tolerance")
        self.ros = RosConfig(**cfg["ros"])
        if ([s for s, _ in self.ros.cameras] != ["hand_right"]
                or [s for s, _ in self.ros.depth_cameras] != ["hand_right"]):
            raise ValueError("right wrist RGB and aligned depth required")
        self.kin = RealManKinematics()
        self.env = PlannerEnv(self.ros, execute=execute, **cfg["planner"])

    def grip(self, obs):
        value, stamp = obs.grippers.get("right", (None, 0))
        if (value is None or not 0 <= value <= GRIPPER_STROKE_M + .003
                or not 0 <= monotonic()-stamp <= self.ros.max_feedback_age):
            raise ValueError("missing or stale gripper feedback")
        return value

    def capture(self):
        # The native read(after=...) filters joint timestamps only. Its RGB
        # dict is shallow-copied, with a new array for each synced exposure.
        started = monotonic()
        obs = self.env.read(after=started)
        first = obs.rgb["hand_right"]
        while True:
            now = monotonic()
            missing = []
            if obs.rgb["hand_right"] is first:
                missing.append("fresh synchronized wrist RGB-D")
            stamp = obs.grippers.get("right", (None, 0))[1]
            if stamp <= started or now - stamp > self.ros.max_feedback_age:
                missing.append(f"fresh gripper feedback on {self.ros.gripper_right_topic}")
            if not missing:
                break
            remaining = self.ros.wait_timeout - (now-started)
            if remaining > 0:
                try:
                    obs = self.env.read(after=obs.joint_received_at, timeout=remaining)
                    continue
                except TimeoutError as exc:
                    # The final timeout may be shorter than one joint update.
                    if monotonic() - obs.joint_received_at > self.ros.max_feedback_age:
                        missing.append(str(exc))
            raise TimeoutError("timed out waiting for " + " and ".join(missing))
        return (self.kin.forward("right", obs.joints), self.grip(obs),
                obs.rgb["hand_right"], obs.depths["hand_right"], None)

    def apply(self, start, path, width, holds):
        if not 0 <= width <= GRIPPER_STROKE_M:
            raise ValueError("gripper target outside stroke")
        observed = self.env.read(images=False, after=monotonic())
        self.grip(observed)
        seed = np.asarray(observed.joints, float)
        if seed.shape != (6,) or not np.isfinite(seed).all():
            raise ValueError("invalid joint feedback")
        actual = self.checked_tcp(seed)
        if not tools._pose_reached(actual, start, self.settings):
            raise ToolError("move_to", "arm moved since observation")
        for tcp in path:
            self.box.check("move_to", rigid(tcp))
        moving = len(path) > 0 and not any(
            np.allclose(pose, path[-1], atol=1e-7, rtol=0) for pose in (start, actual))
        if self.limit-self.env.published < 1 + int(moving):
            raise EpisodeFinished("truncated")
        if moving:
            target = self.preflight(actual, path[-1], seed, len(path))
        if not self.env.execute:
            return 0, []
        if moving:
            self.env.verify("movel", self.kin, seed, self.seed_tolerance, grip=True)
        self.check_seed(seed)
        tools.set_gripper(self.env, arm="right", gripper=width, remaining=self.limit-self.env.published)
        if not len(path):
            readings = [self.grip(self.env.read(after=monotonic())) for _ in range(holds)]
            return holds, readings
        if moving:
            self.check_seed(seed)

            def monitor(obs, sent):
                self.feedback(obs, 1, target, path[-1], sent, None)

            def settle(stamp):
                self.wait_for_segment(1, target, path[-1], stamp)

            self.env.move("movel", path[-1], monitor, settle)
        return len(path), []

    def checked_tcp(self, q):
        low, high = self.kin._engine.limits_right
        if q.shape != (6,) or not np.all((low <= q) & (q <= high)):
            raise ToolError("move_to", "invalid joint feedback or joint limit")
        actual = rigid(self.kin.forward("right", q))
        self.box.check("move_to", actual)
        return actual

    def preflight(self, start, goal, seed, count):
        # Sample the expected MoveL path for local checks only.
        rotations = Slerp([0, 1], Rotation.from_matrix([start[:3, :3], goal[:3, :3]]))
        delta = goal[:3, 3]-start[:3, 3]
        count = max(count, int(np.ceil(np.linalg.norm(delta)/.01)),
                    int(np.ceil(tools._rotation_error_deg(start, goal)/3)))
        for t in np.linspace(0, 1, count+1)[1:]:
            tcp = np.eye(4)
            tcp[:3, 3] = start[:3, 3]+t*delta
            tcp[:3, :3] = rotations(t).as_matrix()
            self.box.check("move_to", tcp)
            q = self.kin.solve_translation("right", tcp[:3, 3].tolist(), seed,
                                           rotation=tcp[:3, :3])
            if np.rad2deg(np.max(abs(q-seed))) > self.settings.max_jump_deg:
                raise ToolError("move_to", "excessive joint jump")
            if not tools._pose_reached(rigid(self.kin.forward("right", q)), tcp, self.settings):
                raise ToolError("move_to", "IK outside pose tolerance")
            samples = tools.interpolate_joints(seed, q, self.settings.max_step_deg, 10000)
            for sample in samples:
                self.box.check("move_to", self.kin.forward("right", sample))
            seed = q
        return seed

    def check_seed(self, seed):
        current = np.asarray(self.env.read(images=False, after=monotonic()).joints)
        if current.shape != (6,) or not np.isfinite(current).all():
            raise ToolError("move_to", "invalid initial joint feedback")
        error = abs(current-seed)
        if error.max() > self.seed_tolerance:
            raise ToolError("move_to", f"initial J{error.argmax()+1} drifted "
                            f"{np.degrees(error.max()):.3f} deg before motion")

    def wait_for_segment(self, index, target, tcp, sent_at):
        deadline = sent_at + self.settings.settle_timeout
        after = sent_at
        window = []
        last = "no fresh feedback"
        while (remaining := deadline-monotonic()) > 0:
            try:
                obs = self.env.read(images=False, after=after, timeout=remaining)
            except TimeoutError:
                break
            if obs.joint_received_at > deadline:
                break
            if obs.joint_received_at <= after:
                raise ToolError("move_to", f"segment {index}: stale or late joint feedback")
            after = obs.joint_received_at
            settled, last = self.feedback(obs, index, target, tcp, sent_at, window)
            if settled:
                return
        raise ToolError("move_to", f"segment {index} settling timeout: {last}")

    def feedback(self, obs, index, target, tcp, sent_at, window):
        q = np.asarray(obs.joints, float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ToolError("move_to", f"segment {index}: invalid joint feedback")
        actual = self.checked_tcp(q)
        error = abs(target-q)
        joint = int(error.argmax()) + 1
        peak = float(np.degrees(error.max()))
        mm = float(np.linalg.norm(actual[:3, 3]-tcp[:3, 3])*1000)
        rotation = tools._rotation_error_deg(actual, tcp)
        # MoveL commands a Cartesian goal. Local IK only guards against
        # an unexpected joint configuration, independently of pre-motion drift.
        limits = self.arrival
        stamp = obs.joint_received_at
        duration = 0.
        if window is not None:
            if (peak > limits.joint_deg or mm > limits.position_mm
                    or rotation > limits.orientation_deg):
                window.clear()
            else:
                if window:
                    _, q0, tcp0 = window[0]
                    if (stamp - window[-1][0] > .05
                            or np.max(abs(q-q0)) > np.deg2rad(.1)
                            or np.linalg.norm(actual[:3, 3]-tcp0[:3, 3]) > .0003
                            or tools._rotation_error_deg(actual, tcp0) > .1):
                        window.clear()
                window.append((stamp, q, actual))
                duration = stamp - window[0][0]
        settled = duration >= limits.stable_s
        last = f"J{joint} error {peak:.3f} deg, TCP {mm:.2f} mm / {rotation:.2f} deg"
        if self.trace:
            row = dict(segment=index, published=self.env.published, sent_at=sent_at,
                       received_at=obs.joint_received_at, target_rad=target.tolist(), actual_rad=q.tolist(),
                       target_tcp=tcp.tolist(), actual_tcp=actual.tolist(),
                       worst_joint=joint, max_error_deg=peak, position_error_mm=mm,
                       orientation_error_deg=rotation, stable_samples=len(window or ()),
                       stable_s=duration, settled=settled)
            with self.trace.open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False)+"\n")
        return settled, last
