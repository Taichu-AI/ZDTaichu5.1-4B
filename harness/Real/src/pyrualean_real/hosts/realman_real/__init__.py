"""Single right RM65-B host for the unmodified LIBERO no-VLA robot."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pyrualean._backend import EpisodeFinished, ToolError
from pyrualean.libero import LiberoRobot
from ..libero_adapter.frames import Frames, opening as gripper_opening
from ..libero_adapter.observation import Frame, convert, state_envelope
from pyrualean.hosts.rpent_libero import Cell as Cell, dump_card as dump_card
from .motion import GRIPPER_STROKE_M, feedback, plan, rigid
from ..real_robot_common.paths import CONFIG_DIR, load_config
from ..real_robot_common.calibration import Calibration


def _sight():
    from ..real_robot_common import sight as real_robot_sight

    return real_robot_sight

DEFAULT_CONFIG = CONFIG_DIR / "realman.yaml"


MOTIONS = LiberoRobot.STATEFUL_TOOLS.difference(LiberoRobot.VLA_PRIMITIVES)


def make_backend(toolkit):
    return toolkit


def boot(cell, out_dir, *, task_language, config=DEFAULT_CONFIG,
         execute=False, sam3_endpoint=None, rpent_root=None, no_vla=True, realman=True):
    if not no_vla:
        raise ValueError("RealMan requires no-vla")
    cfg = load_config(config, robot="realman")
    host = Backend(Path(out_dir), task_language, cfg, cell.max_episode_steps)
    if sam3_endpoint:
        from ..sam3_http import Sam3Http
        host.sam = Sam3Http(sam3_endpoint)
    try:
        from ..real_robot_common.environment import apply_sdk_paths
        apply_sdk_paths(cfg)
        from .hardware import Hardware
        host.hardware = Hardware(cfg, execute, host.limit, trace=host.out/"joint_feedback.jsonl")
        host.record(*host.hardware.capture())
        audit = dict(config=cfg, execution_enabled=execute, cameras=dict.fromkeys(
            LiberoRobot.CAMERAS, "hand_right"))
        (host.out/"audit.json").write_text(json.dumps(audit, indent=2))
        return host, []
    except BaseException:
        host.close()
        raise


def opening(width):
    return gripper_opening(width, stroke=GRIPPER_STROKE_M, feedback_margin=.003)


class Backend:
    def __init__(self, out, task, cfg, limit):
        self.state = self
        self.out, self.task, self.limit = out, task, limit
        self.mapping = Frames(cfg["frames"]["world_from_base"], cfg["frames"]["tcp_from_eef"])
        self.world, self.tool = self.mapping.world, self.mapping.tool
        calibration = Calibration.from_mapping(cfg["calibration"],
                                            cameras=("hand_right",), parents={"hand_right": "right"})
        self.camera = calibration.camera("hand_right")
        if self.camera.parent != "right" or self.camera.model != "pinhole":
            raise ValueError("expected right TCP pinhole calibration")
        self.frames = []
        self.hardware = self.sam = None
        self.cancelled = False
        self.motion_error = None

    def record(self, tcp, width, rgb, depth, native_xyz):
        idx = len(self.frames)
        tcp, width = rigid(tcp), opening(width)
        eef, optical, xyz = convert(tcp, depth, native_xyz, self.camera, self.mapping)
        if self.hardware and (depth is None or not np.isfinite(xyz).all(axis=2).any()):
            raise ValueError("no valid wrist depth")
        envelope = state_envelope(idx, self.task, eef, width,
                                  truncated=self.env_steps() >= self.limit)
        self.frames.append(Frame(self.out/"steps"/f"{idx:04d}", envelope, rgb, depth,
                                 xyz, self.camera, optical, sight=_sight))
        self.tcp, self.eef, self.width = tcp, eef, width

    def frame(self, step):
        if type(step) is not int or not -1 <= step < len(self.frames):
            raise ToolError("step", "unknown observation")
        return self.frames[step]

    def artifact_path(self, name, step=-1):
        files = self.frame(step).files
        if name not in files:
            raise ToolError("artifact", "unknown artifact")
        return files[name]

    def artifact(self, name, step=-1):
        return self.artifact_path(name, step).read_bytes()

    def execute_tool(self, name, input_dict):
        if self.cancelled:
            raise EpisodeFinished("cancelled")
        frame = self.frame(input_dict.get("step", -1))
        if name == "view_env_state":
            return SimpleNamespace(result=frame.envelope)
        if name in ("segment", "back_project", "view_camera_meta"):
            return frame.query(name, input_dict, self.sam)
        if name not in MOTIONS:
            raise ToolError(name, "unsupported primitive")
        if self.env_steps() >= self.limit:
            raise EpisodeFinished("truncated")
        start, before, issued = self.eef, self.width, self.env_steps()
        try:
            width, targets, poses = plan(name, input_dict, start)
            path = [rigid(self.mapping.command(pose)) for pose in poses]
            intent = dict(tool=name, gripper_distance=width, tcp=[p.tolist() for p in path])
            with (self.out/"intents.jsonl").open("a") as log:
                log.write(json.dumps(intent, allow_nan=False)+"\n")
            steps, measured = 0, []
            if self.hardware:
                holds = input_dict.get("steps", input_dict.get("max_steps"))
                steps, measured = self.hardware.apply(self.tcp, path, width, holds)
                self.record(*self.hardware.capture())
            readings = [before, *map(opening, measured), self.width]
            data = feedback(name, input_dict, start, self.eef, targets, steps, readings)
        except BaseException as exc:
            if self.env_steps() != issued:
                self.motion_error = dict(type=type(exc).__name__, message=str(exc), tool=name,
                                         published=self.env_steps()-issued)
                self.cancel()
            if isinstance(exc, (ToolError, EpisodeFinished)) or not isinstance(exc, Exception):
                raise
            raise ToolError(name, str(exc)) from exc
        current = self.frames[-1].envelope
        data.update(terminated=False, truncated=current["truncated"])
        return dict(current, log=dict(tool=name, result=data))

    def env_steps(self):
        return self.hardware.env.published if self.hardware else 0

    def episode_over(self):
        return self.cancelled or self.env_steps() >= self.limit

    def solved(self):
        return False

    def cancel(self):
        self.cancelled = True
        if self.hardware:
            self.hardware.env.cancel()

    def close(self):
        if self.hardware:
            self.hardware.env.close()
