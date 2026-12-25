"""AgileX Piper host for the shared RoboTwin no-VLA task runner."""
import json
import signal
import time
from pathlib import Path
from types import SimpleNamespace

from pyrualean._backend import EpisodeFinished, ToolError
from ..robotwin_adapter import observe
from pyrualean.hosts.rpent_robotwin import dump_card as dump_card
from .config import CALIBRATION, DEPTH_FRAMES


def make_backend(toolkit):
    return toolkit


def boot(cell, out_dir, *, execute=False, calibration=None,
         rpent_root=None, env_only=True, agilex=True):
    if not env_only:
        raise ValueError("AgileX requires no-vla")
    backend = Backend(cell, Path(out_dir).resolve(), calibration)
    try:
        from ..real_robot_common.environment import apply_sdk_paths
        from ..real_robot_common.paths import load_config
        apply_sdk_paths(load_config(backend.calibration, robot="agilex"))
        import rospy

        rospy.init_node("pyrualean_task", anonymous=True, disable_signals=True,
                        disable_rosout=True)
        for signum in (signal.SIGINT, signal.SIGTERM):
            backend.handlers[signum] = signal.signal(signum, backend.interrupt)
        if execute:
            from .hardware import Guard, Live

            backend.live = Live(Guard(), backend.log)
            backend.live.start(backend.args)
        backend.capture()
        return backend, []
    except BaseException:
        backend.close()
        raise


class Backend:
    def __init__(self, cell, out, calibration=None):
        self.state = self
        self.cell = cell
        self.args = SimpleNamespace(task=cell.task, out=out)
        self.calibration = Path(calibration or CALIBRATION).resolve()
        self.live = self.plan = None
        self.frames = []
        self.actions = 0
        self.cancelled = self.previewed = self.closed = False
        self.motion_error = None
        self.handlers = {}
        self.stream = (out / "events.jsonl").open("x", buffering=1)

    def log(self, event, **data):
        self.stream.write(json.dumps(dict(time=time.time(), event=event, **data),
                                     ensure_ascii=False, allow_nan=False) + "\n")

    def capture(self):
        index = len(self.frames)
        folder = self.args.out / f"step-{index:03}"
        folder.mkdir()
        from .observation import capture_frame

        source = folder / "rgbd"
        capture_frame(source, depth_frames=DEPTH_FRAMES)
        snap = observe(self.cell, folder, source=source, calibration=self.calibration)
        self.log("observation", step=index, source=str(source), calibration=str(self.calibration),
                 state=snap.robot, joints=snap.joints)
        snap.view["step"] = index
        snap.view["state"]["episode_status"]["take_action_cnt"] = self.steps()
        self.frames.append(snap)
        return snap

    def steps(self):
        return self.live.steps if self.live else 0

    env_steps = steps

    def solved(self):
        return False

    def episode_over(self):
        return self.cancelled or self.previewed or self.steps() >= self.cell.max_episode_steps

    def frame(self, step=-1):
        if type(step) is not int or not -1 <= step < len(self.frames):
            raise ToolError("observation", "unknown observation")
        return self.frames[step]

    def artifact_path(self, name, step=-1):
        return self.frame(step).artifact_path(name)

    def artifact(self, name, step=-1):
        return self.frame(step).artifact(name)

    def load(self, name, step=-1):
        return self.frame(step).load(name)

    def execute_tool(self, name, input_dict):
        if getattr(self, "cancelled", False):
            raise EpisodeFinished("cancelled")
        if name == "view_env_state":
            return SimpleNamespace(result=self.frame(input_dict.get("step", -1)).view)
        if name in ("sample_world_xyz", "query_world_map"):
            snap = self.frame(input_dict.get("step", -1))
            result = snap.execute_tool(name, dict(input_dict, step=-1))
            return dict(result, step_idx=snap.view["step"])
        if name == "render":
            try:
                snap = self.capture()
            except BaseException as exc:
                self.abort(exc)
                raise
            return dict(snap.view, log=dict(tool=name, result=dict(step=snap.view["step"])))
        if name not in ("move_to", "rotate_wrist", "set_gripper", "release"):
            raise ToolError(name, "unsupported primitive")
        if getattr(self, "previewed", False) or self.steps() >= self.cell.max_episode_steps:
            raise EpisodeFinished("preview_complete" if self.previewed else "truncated")
        prior = self.frame()
        snap = prior
        from .motion import Plan, PlanFailure, failure_feedback, motion

        if self.plan is None:
            self.plan = Plan(self.log)
        self.log("primitive", name=name, args=input_dict)
        try:
            if self.live:
                snap = self.live.preflight(prior)
                self.log("preflight", joints=snap.joints, state=snap.robot,
                         held_m=self.live.held.copy())
            action, params = motion(name, input_dict, snap.robot)
            self.plan.prepare(snap, action, params)
        except (PlanFailure, ValueError) as exc:
            details = failure_feedback(exc)
            self.log("rejected", reason=str(exc), **details)
            if name not in ("move_to", "rotate_wrist"):
                raise ToolError(name, str(exc)) from exc
            payload = dict(completed=False, success=False, plan_status="Failure",
                           requested_steps=0, executed_steps=0, waypoints=0,
                           stop_reason="plan_failed", **details)
            return dict(prior.view, log=dict(tool=name, result=payload))
        except BaseException as exc:
            self.abort(exc)
            raise
        if not self.live:
            self.previewed = True
            self.log("preview", executed=False, target=params)
            payload = dict(success=False, plan_status="NotExecuted", executed_steps=0,
                           waypoints=self.plan.waypoints, stop_reason="preview")
            return dict(prior.view, log=dict(tool=name, result=payload))
        if self.steps() + self.plan.waypoints > self.cell.max_episode_steps:
            self.cancel()
            raise EpisodeFinished("truncated")
        self.actions += 1
        self.live.plan = self.plan
        try:
            result = self.live.execute_tool(action, params)
            current = self.capture()
        except BaseException as exc:
            self.abort(exc)
            raise
        return dict(current.view, log=dict(tool=name, result=result["log"]["result"]))

    def abort(self, exc):
        self.motion_error = dict(type=type(exc).__name__, message=str(exc) or type(exc).__name__)
        self.cancel()
        self.log("aborted", error=repr(exc), publication_stopped=True)

    def cancel(self):
        self.cancelled = True
        if self.live:
            self.live.guard.stop()

    def interrupt(self, signum, frame):
        self.cancel()
        raise KeyboardInterrupt

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.cancel()
        try:
            if self.live:
                self.live.close()
        finally:
            for signum, handler in self.handlers.items():
                signal.signal(signum, handler)
            self.stream.close()
