"""Adapt freshly collected robot observations to RoboTwin conventions."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pyrualean._backend import ToolError
from ..real_robot_common.paths import CONFIG_DIR
from .frames import RECORDED_SEPARATION_M, REPLAY_ORIGIN, RIG_SEPARATION_M, STROKE, TABLE_Z_M, Frames
from .kinematics import reconcile
from .observation import convert, query


class Observation:
    def __init__(self, folder, out, cell, frames, calibration):
        self.frames = frames
        self.state = self
        self.root = out / "observation"
        self.root.mkdir()
        packet = json.loads((folder / "state.json").read_text())
        raw = packet["state"]
        rgbd = packet.get("rgbd")
        checks = reconcile(raw)
        self.robot = frames.observe(raw)
        self.joints = {side: raw[side].get("joints_rad") for side in ("left", "right")}
        for side, check in checks.items():
            opening = float(raw[side]["gripper_distance"])
            check.update(opening_m=opening, clipped=opening > STROKE)
        self.maps = convert(folder, self.root, raw, frames, calibration, rgbd)
        self.files = {p.name: p for p in self.root.iterdir()}
        self.view = dict(step=0, task_language=cell.task, terminated=False, truncated=False,
                         state=dict(robot_state=self.robot, episode_status=dict(
                             take_action_cnt=0, step_lim=cell.max_episode_steps, eval_success=False)))
        report = dict(source=str(folder), origin=frames.origin, separation_m=frames.separation_m,
                      recorded_separation_m=RECORDED_SEPARATION_M,
                      estimated_virtual_table_z_m=TABLE_Z_M + frames.origin[2],
                      calibration=str(calibration), rgbd=rgbd,
                      maps=list(self.maps), joint_checks=checks, execution_enabled=False)
        (out / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))

    def artifact_path(self, name, step=-1):
        if step not in (-1, 0) or name not in self.files:
            raise ToolError("artifact", f"no recorded {name} at step {step}")
        return self.files[name]

    def artifact(self, name, step=-1):
        return self.artifact_path(name, step).read_bytes()

    def load(self, name, step=-1):
        return np.load(self.artifact_path(name, step), allow_pickle=False)

    def execute_tool(self, name, input_dict):
        if input_dict.get("step", -1) not in (-1, 0):
            raise ToolError(name, "observation has only one frame")
        if name == "view_env_state":
            return SimpleNamespace(result=self.view)
        if name in ("sample_world_xyz", "query_world_map"):
            return query(name, input_dict, self.maps)
        raise ToolError(name, "observation adapter only provides state and spatial queries")


def observe(cell, out_dir, *, source, calibration=None):
    """Convert the current frame saved by the live capture pipeline."""
    path = Path(calibration) if calibration else CONFIG_DIR / "agilex.yaml"
    return Observation(Path(source), Path(out_dir), cell,
                       Frames(REPLAY_ORIGIN, RIG_SEPARATION_M), path.resolve())
