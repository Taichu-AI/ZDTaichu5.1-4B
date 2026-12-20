"""Opt-in physical workspace on the unchanged RGB, code-only robot controller."""

from dataclasses import asdict, replace, dataclass
from typing import ClassVar

from .physical import PerceptionTools, PhysicalRuntime, PhysicalWorkspace
from .physical.state_api import WorkspaceState
from .robodojo_xpl_rgb import ADAPTER as BASE_ADAPTER
from .robodojo_xpl_rgb import RobodojoOfficialColourRobot


@dataclass(frozen=True)
class JointPlanReceipt:
    plan_id: str
    path_completed: bool
    steps_used: int
    completed_waypoints: int
    blocked: bool
    reason: str | None = None


class RobodojoPhysicalRobot(RobodojoOfficialColourRobot):
    NAME = "robodojo_xpl_rgb_physical"
    STATEFUL_TOOLS = RobodojoOfficialColourRobot.STATEFUL_TOOLS | {"execute_joint_plan"}

    def execute_joint_plan(self, *, arm, joint_path, start_joints, plan_id):
        return self._stateful("execute_joint_plan", dict(arm=arm, joint_path=joint_path,
            start_joints=start_joints, plan_id=plan_id),
            lambda p: JointPlanReceipt(**{k: p[k] for k in JointPlanReceipt.__dataclass_fields__ if k in p}))

    RESULT_TYPES: ClassVar[tuple[type, ...]] = tuple(
        cls
        for cls in RobodojoOfficialColourRobot.RESULT_TYPES
        if cls.__name__ not in {"Move", "Home", "Gripper"}
    )

    def _summary(self, tool, payload):
        summary = super()._summary(tool, payload)
        if tool == "execute_joint_plan":
            summary.update(payload)
        if tool in self.STATEFUL_TOOLS:
            for key in ("holding", "reached", "width_m"):
                summary.pop(key, None)
        return summary

    def move_to(
        self, xyz, arm="right", gripper=0, pitch=None, yaw=None, roll=None, path="auto"
    ) -> str:
        """Move the TCP to world xyz (metres), with pitch/yaw/roll in degrees.

        Unspecified angles retain the current orientation. gripper: CLOSE=1,
        OPEN=-1, KEEP=0. path: line near objects, joint in free space, auto
        allows joint fallback. Returns a receipt ID: physical.read(id) contains
        numeric errors, poses, budget and execution diagnostics, not object success.
        """
        return super().move_to(xyz, arm, gripper, pitch, yaw, roll, path)

    def set_gripper(self, arm, gripper, opening=None) -> str:
        """Close (1) or open (-1) a gripper; optional opening in (0,1] with OPEN.

        Returns a physical.read(id) receipt with the reported opening and budget.
        Opening alone cannot establish which object is held; use a workspace relation.
        """
        return super().set_gripper(arm, gripper, opening)

    def home(self, arm="both") -> str:
        """Return left/right/both arms to initial joint angles, preserving grippers.

        Low TCP first lifts up to 6 cm, then joints swing without collision planning.
        Clear obstacles first. Returns a physical.read(id) receipt with numeric
        joint error and budget; this does not establish task completion.
        """
        return super().home(arm)

    def __init__(self, *args, primitives="no-vla", **kwargs):
        if primitives != "no-vla":
            raise ValueError("physical mode requires no-vla primitives")
        super().__init__(*args, primitives=primitives, **kwargs)
        self._physical = None
        self._perception = PerceptionTools(self)
        self._execution = None

    def _bind_physical_workspace(self, workspace):
        self._physical = PhysicalWorkspace(self, workspace / "physical")
        self._execution = PhysicalRuntime(self._physical)
        self._workspace_state = WorkspaceState(self._physical)

    @property
    def tools(self):
        """Physical toolkit: perception, tracking and explicit geometry; see catalog()."""
        return self._perception

    @property
    def perception(self):
        """RGB tools: locate/segment/back_project/image/show/state; catalog() lists limits."""
        return self._perception

    @property
    def execution(self):
        """Runtime execute(...) and inspect_requirements(names); see physical manual."""
        if self._execution is None:
            raise RuntimeError("physical runtime must be bound by ArmToolkit")
        return self._execution

    @property
    def physical(self):
        """Episode-local physical workspace; see physical mode manual for its methods."""
        if self._physical is None:
            raise RuntimeError("physical workspace must be bound by ArmToolkit")
        return self._workspace_state

    def _stateful(self, tool, kwargs, build):
        guard = getattr(self, "_system_guard", None)
        if guard is not None:
            guard()
        if self._physical is None:
            raise RuntimeError("physical workspace must be bound by ArmToolkit")
        workspace = self._physical
        workspace._before_motion()
        start = len(self._ledger.records)
        result = None
        try:
            result = super()._stateful(tool, kwargs, build)
        finally:
            workspace._motion_attempted()
            commands = [r.to_dict() for r in self._ledger.records[start:] if r.stateful]
            if commands:
                values = asdict(result) if result is not None else {}
                for key in ("holding", "reached", "width_m"):
                    values.pop(key, None)
                receipt = workspace._record_command(tool, kwargs, values, commands)
        return receipt


ADAPTER = replace(
    BASE_ADAPTER,
    name=RobodojoPhysicalRobot.NAME,
    robot_cls=RobodojoPhysicalRobot,
    knowledge="robodojo_xpl_rgb_physical",
)
