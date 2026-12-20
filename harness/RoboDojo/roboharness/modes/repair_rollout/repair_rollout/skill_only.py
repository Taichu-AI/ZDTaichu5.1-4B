"""Recovery v2 public surface; shared Physical implementations remain untouched.

Evidence, files, Python locals, motion plans and physical checkpoints remain
execution infrastructure. Only semantic object/program memory is disabled.
"""

import copy
import inspect

from pyrualean.physical.system.toolkit import Actions, PhysicalTools
from pyrualean.physical.perception import PerceptionTools
from pyrualean.physical.system.workspace import StateView
from .cells import AuditedPhysicalTools, CellToolkit
from .prompts import ACTOR, operating_knowledge


class SkillView:
    """Episode-local skill notes. Only the harness certifies whole-task success."""

    def __init__(self, store, owner):
        self._store, self._owner = store, owner

    def status(self):
        """Read local skill notes; stored positions are never current observations."""
        return self._store.model_status()

    def read(self, skill_id):
        """Read a local skill note by ID; global frozen examples use read_skill."""
        return copy.deepcopy(self._store.skills[skill_id])

    def add_skill(self, text, evidence_ids=None, kind="lesson"):
        """Keep a supported lesson, failure or local_success; never task_success.

        Functions/code tutorials may be included as text and are never executed.
        """
        evidence_ids = StateView(self._store, self._owner)._evidence(evidence_ids)
        result = self._store.add_skill(text, evidence_ids, kind, persist=False)
        row = self._store.skills[result["skill_id"]]
        row.update(
            source_identity=copy.deepcopy(getattr(self._owner, "skill_source", {})),
            certification="episode-local note; not native whole-task success",
        )
        self._store.flush()
        return result


class RecoveryTools(AuditedPhysicalTools):
    def catalog(self):
        result = super().catalog()
        result["get_source"] = dict(
            backend="public robot and perception/planning function implementation",
            limitations="Read-only predefined API source; skill code is never auto-executed.",
        )
        return result

    def observe(self, label="program observation"):
        """Capture current RGB; return an evidence ID for frame() or skill notes."""
        return super().observe(label)

    def get_source(self, name, include_helpers=True):
        """Read a predefined tools, robot or workspace skill API implementation."""
        from pyrualean.physical.system.source import implementation

        if not isinstance(name, str) or name.startswith("programs."):
            raise ValueError(
                "saved program memory is unavailable; use a predefined public API"
            )
        return implementation(
            self._owner,
            {
                "tools": (type(self), PhysicalTools, PerceptionTools),
                "robot": (Actions,),
                "workspace": (SkillView,),
            },
            name,
            include_helpers,
        )

    def describe(self, name):
        """Read signatures and documentation for available predefined public APIs."""
        if isinstance(name, str) and name.startswith("workspace."):
            info = self.get_source(name, include_helpers=False)
            return {
                key: info[key] for key in ("name", "signature", "description", "kind")
            }
        value = super().describe(name)
        from pyrualean.physical.system.measurement_binding import BOUND_TOOLS

        if name.removeprefix("tools.") in BOUND_TOOLS:
            method = getattr(PerceptionTools, name.removeprefix("tools."))
            signature = inspect.signature(method)
            value["signature"] = str(
                signature.replace(
                    parameters=[
                        p for p in signature.parameters.values() if p.name != "self"
                    ]
                )
            )
            value["description"] = inspect.getdoc(method) or ""
        return value

    def __getattr__(self, name):
        value = super().__getattr__(name)
        if not callable(value):
            return value

        def measured(*args, **kwargs):
            if "object_id" in kwargs:
                raise ValueError(
                    "object memory is unavailable; retain estimates in Python and re-observe"
                )
            return value(*args, **kwargs)

        return measured


def install(kit):
    """Apply only to a recovery-owned instance, including a restored workspace."""
    kit.skill_only = True
    for name in ("objects", "programs", "memory"):
        kit.store.data[name] = {}
    kit.store.published_programs = set()
    kit.store.bank = None
    kit.store.model_status = lambda: dict(
        skills={
            k: dict(text=v["text"], kind=v["kind"]) for k, v in kit.store.skills.items()
        }
    )
    kit._globals["workspace"] = SkillView(kit.store, kit)
    kit._globals["tools"] = RecoveryTools(kit)
    kit.store.flush()


class SkillOnlyToolkit(CellToolkit):
    def __init__(self, *args, **kwargs):
        # No implicit Physical task bank, even if the ambient environment has one.
        kwargs.pop("task_name", None)
        kwargs.pop("task_memory_root", None)
        super().__init__(*args, **kwargs)
        install(self)


def actor_prompt():
    return ACTOR.replace(
        "Workspace is episode-local; establish object references before updating them.",
        "Workspace holds only supported skill notes. Use Python variables/functions for execution state; re-observe object poses. Stored skill code is reference text and is never automatically executed.",
    )


def api_reference():
    sections = []
    for prefix, classes in [
        ("robot", [Actions]),
        ("tools", [RecoveryTools, PhysicalTools, PerceptionTools]),
        ("workspace", [SkillView]),
    ]:
        seen = set()
        for cls in classes:
            for name, value in cls.__dict__.items():
                if (
                    name.startswith("_")
                    or not callable(value)
                    or name in seen
                    or name in ("checkpoint", "record_point", "branch_frame")
                ):
                    continue
                seen.add(name)
                signature = inspect.signature(value)
                signature = signature.replace(
                    parameters=[
                        p for p in signature.parameters.values() if p.name != "self"
                    ]
                )
                doc = inspect.getdoc(value) or ""
                if name == "observe":
                    doc = "Capture current RGB and return an evidence ID for frame() or skill provenance."
                sections.append(f"{prefix}.{name}{signature}\n{doc}")
    return "\n\n".join(sections) + "\n\n" + operating_knowledge()
