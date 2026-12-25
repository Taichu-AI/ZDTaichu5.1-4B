"""Reference AUBO C5 transport and checked motion primitives, loaded only for live use."""
from time import monotonic

import numpy as np

from pyrualean._backend import ToolError
from ..real_robot_common import tools
from .driver.env import AuboEnv, RosConfig
from .driver.kinematics import ARM_LAYOUT, AuboKinematics


def check_finger_height(tcp, floor):
    # Conservative box around both open Pika fingers in the calibrated TCP frame.
    x, y, z = tcp[2, :3]
    low = tcp[2, 3] + min(-.112 * x, .001 * x) - .105 * abs(y) - .020 * abs(z)
    if not np.isfinite(low) or low < floor:
        raise ToolError("move_to", f"finger height {low:.4f} m below limit {floor:.4f} m")


class Hardware:
    def __init__(self, config, execute, limit):
        self.limit = limit
        self.floor = config.get("min_finger_z_m")
        self.ros = RosConfig(**config.get("ros", {}))
        self.motion = tools.MotionSettings(**config.get("motion", {}))
        self.workspace = tools.ArmWorkspace.from_mapping(config["workspace"], arms=("right",))
        self.kin = AuboKinematics(urdf_path=config.get("urdf_path"),
                                  meshes_dir=config.get("meshes"))
        self.env = AuboEnv(self.ros, execute=execute, publish_rate=config.get("publish_rate", 100))

    def capture(self):
        obs = self.env.read(after=monotonic())
        distance, stamp = obs.grippers.get("right", (None, 0))
        if distance is None or monotonic() - stamp > self.ros.max_feedback_age:
            raise ValueError("missing or stale gripper feedback")
        return (self.kin.forward("right", obs.joints), distance,
                obs.rgb["hand_right"], obs.depths.get("hand_right"))

    def apply(self, path, grip, holds):
        for tcp in path:
            self.workspace.check("move_to", "right", tcp[:3, 3].tolist())
            if self.floor is not None:
                check_finger_height(tcp, self.floor)
        # Check IK, joint limits, FK and command budget before changing the grasp.
        seed = np.asarray(self.env.read(images=False).joints)
        remaining = self.limit - self.env.published - 1
        for tcp in path:
            goal = self.kin.solve_translation("right", tcp[:3, 3].tolist(), seed,
                                              rotation=tcp[:3, :3])
            if np.max(np.abs(goal - seed)) > np.deg2rad(self.motion.max_jump_deg):
                raise ToolError("move_to", "joint jump exceeds configured limit")
            if not tools._pose_reached(self.kin.forward("right", goal), tcp, self.motion):
                raise ToolError("move_to", "IK solution failed the FK pose check")
            joints = tools.interpolate_joints(seed, goal, self.motion.max_step_deg, remaining)
            if self.floor is not None:
                for q in joints:
                    check_finger_height(self.kin.forward("right", q), self.floor)
            remaining -= len(joints)
            seed = goal
        if not self.env.execute:
            return 0
        tools.set_gripper(self.env, arm="right", gripper=grip,
                          remaining=self.limit - self.env.published)
        used = 0
        if not path:
            # Hold the distance command while feedback advances, without republishing.
            for _ in range(holds):
                self.env.read(after=monotonic())
                used += 1
        for tcp in path:
            report = tools.move_to(
                self.env, self.kin, self.motion, layout=ARM_LAYOUT, arm="right",
                xyz=tcp[:3, 3].tolist(), quat=tools.tcp_quat(tcp[:3, :3]), gripper=None,
                workspace=self.workspace, orientation_format="quat",
                remaining=self.limit - self.env.published,
            )
            used += 1
            if not report["reached"]:
                break
        return used
