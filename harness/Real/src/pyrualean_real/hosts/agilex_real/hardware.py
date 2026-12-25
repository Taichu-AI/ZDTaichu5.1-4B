"""Single-arm ROS transport for native PyRUA moves."""
import sys
from types import SimpleNamespace

import numpy as np

from pyrualean_real.hosts.robotwin_adapter.frames import STROKE
from .motion import ARM_LAYOUT, AgilexAlohaKinematics, SIDES, continuous_path, tools

SPAN = dict(left=slice(0, 6), right=slice(6, 12))


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


class Guard:
    """Local publication gate. Cancellation never sends commands to the robot."""

    def __init__(self):
        self.armed = False
        self.stopped = False

    def arm(self):
        check(not self.stopped, "task already stopped")
        self.armed = True

    def stop(self):
        self.stopped = True
        self.armed = False

    def interrupt(self, signum, frame):
        if not self.stopped:
            self.stop()
            raise KeyboardInterrupt


class Live:
    def __init__(self, guard, log):
        self.guard, self.log = guard, log
        self.pub, self.held = {}, {}
        self.steps = 0
        self.plan = self.toolkit = None
        self.kin = AgilexAlohaKinematics()

    def start(self, args):
        import rospy
        from sensor_msgs.msg import JointState
        from .native.env import AgilexAlohaEnv, RosConfig
        self.ros, self.message = rospy, JointState

        def factory(config):
            self.names = list(config.joint_names)
            for side in SIDES:
                self.pub[side] = rospy.Publisher("/master/joint_"+side, JointState,
                                                 queue_size=None, tcp_nodelay=True)
            return Publisher(self)

        env = AgilexAlohaEnv(RosConfig(), execute=True, publish_rate=100.,
                             publisher_factory=factory)
        self.toolkit = SimpleNamespace(env=env, close=env.close)
        obs = self.feedback()
        self.held = {s: min(STROKE, obs.grippers[s][0]) for s in SIDES}
        self.guard.arm()
        self.log("armed", joints=list(obs.joints), grip=self.held)

    def feedback(self):
        return self.toolkit.env.read(images=False)

    def measured_state(self, frames, obs):
        raw = {}
        for side in SIDES:
            pose = self.kin.forward(side, obs.joints)
            raw[side] = dict(tcp_xyz_m=pose[:3, 3], tcp_rotation=pose[:3, :3],
                             gripper_distance=obs.grippers[side][0])
        return frames.observe(raw)

    def preflight(self, snap):
        obs = self.feedback()
        return SimpleNamespace(frames=snap.frames, robot=self.measured_state(snap.frames, obs),
                               joints={s: obs.joints[SPAN[s]] for s in SIDES})

    def env_steps(self):
        return self.steps

    def solved(self):
        return False

    def follow(self, plan):
        env = self.toolkit.env
        settings = tools.MotionSettings()
        side = plan.side
        start = plan.start.copy()
        start[SPAN[side]] = self.feedback().joints[SPAN[side]]
        # Rebase only the first interval on current feedback, keeping the IK solutions.
        path = plan.path if np.array_equal(start, plan.start) else continuous_path(start, plan.knots)
        sent_at = env.send_joints(path)
        if sent_at is None:
            actual = self.kin.forward(side, start)
            reached = tools._pose_reached(actual, plan.goal, settings)
        else:
            actual, reached = tools._wait_for_target(
                env, self.kin, settings, ARM_LAYOUT, side, plan.goal, sent_at)
        grip = plan.segments[-1]["gripper"]
        if reached and grip is not None and grip != self.held[side]:
            # The native gripper call supplies measured joints, which can lag the
            # last streamed target even when the TCP is within arrival tolerance.
            plan.grip_hold = path[-1, SPAN[side]] if len(path) else start[SPAN[side]]
            env.send_gripper(side, grip)
        self.log("trajectory", arm=side, commands=len(path), waypoints=plan.waypoints,
                 reached=bool(reached), actual_xyz_m=actual[:3, 3].tolist())
        return bool(reached)

    def execute_tool(self, name, args):
        p = self.plan
        s = p.side
        check(name == p.action and args["arm"] == s, "action mismatch")
        check(p.ready and self.guard.armed, "no validated plan")
        p.ready = False
        reached = True
        executed = 0
        if name == "move_to":
            reached = self.follow(p)
            executed = p.waypoints
        elif name == "set_gripper":
            tools.set_gripper(self.toolkit.env, arm=s, gripper=p.params["val"]*STROKE, remaining=1)
            executed = 1
        else:
            raise ValueError(name)
        state = self.measured_state(p.snap.frames, self.feedback())
        xyz = state[s+"_eef_pose"][:3]
        dist = float(np.linalg.norm(np.subtract(xyz, p.params.get("xyz", xyz))))
        self.log("measured", state=state, error_m=dist)
        self.steps += executed
        payload = dict(success=reached, plan_status="Success", executed_steps=executed,
                       waypoints=p.waypoints, final_eef_xyz=xyz, final_dist_m=dist,
                       gripper_val=state[s+"_gripper"],
                       stop_reason="completed" if reached else "target_not_reached")
        if not reached:
            payload.update(error_type="target_not_reached",
                           hint="Final TCP pose was outside arrival tolerance.",
                           suggestion="Check actual pose and images before retrying. Any requested gripper change was skipped.")
        return dict(step=self.steps, terminated=False, truncated=False,
                    state=dict(robot_state=state, episode_status=dict(take_action_cnt=self.steps,
                               step_lim=sys.maxsize, eval_success=False)), log=dict(tool=name, result=payload))

    def close(self):
        self.guard.stop()
        if self.toolkit:
            self.toolkit.close()


class Publisher:
    """Publish only the requested arm, preserving the last commanded grip while carrying."""
    def __init__(self, live):
        self.live = live

    def send(self, v, width):
        live = self.live
        s = live.plan.side
        cmd = live.message()
        cmd.name, cmd.position = live.names, [*v, width]
        cmd.header.stamp = live.ros.Time.now()
        check(live.guard.armed and not live.guard.stopped, "publication cancelled")
        live.pub[s].publish(cmd)
        live.log("published", arm=s, q=v.tolist(), grip_m=width)

    def joints(self, values, grippers):
        s = self.live.plan.side
        # Read the native feedback cache without waiting for each intermediate pose.
        obs = self.live.toolkit.env.read(images=False, timeout=0.)
        q = np.asarray(values)[SPAN[s]]
        error = np.max(np.abs(q - obs.joints[SPAN[s]]))
        check(np.isfinite(error) and error <= np.deg2rad(tools.MotionSettings().max_jump_deg),
              "joint command exceeds native jump limit from feedback")
        self.send(q, self.live.held[s])

    def gripper(self, arm, value, joints):
        plan = self.live.plan
        q = plan.grip_hold if plan.action == "move_to" else np.asarray(joints)[SPAN[arm]]
        self.send(q, float(value))
        self.live.held[arm] = value

    def close(self):
        for pub in self.live.pub.values():
            pub.unregister()
