"""Physical tool semantics with a persistent coding-cell execution surface.

No imports from another mode's policy loop. The pyrualean dependency is an
explicit frozen implementation of Physical tools/adapters (see prepare.py).
"""

import ast
import contextlib
import io
import traceback

from pyrualean.arms import ArmResult, _to_png
from pyrualean._backend import EpisodeFinished
from pyrualean.sandbox import blocked_names
from pyrualean.physical.system.toolkit import (
    PhysicalToolkit,
    PhysicalTools,
    Actions,
    spec,
)
from pyrualean.physical.system.execution_feedback import execution_issue
from pyrualean.physical.system.workspace import plain


class AuditedPhysicalTools(PhysicalTools):
    def check_motion(
        self, xyz, *, arm="right", pitch=None, yaw=None, roll=None, obstacles=None
    ):
        """Find a candidate path without moving; retain backend receipts even without print."""
        result = super().check_motion(
            xyz, arm=arm, pitch=pitch, yaw=yaw, roll=roll, obstacles=obstacles
        )
        self._owner.backend_receipts.append(
            dict(tool="check_motion", result=plain(result))
        )
        return result


class CellToolkit(PhysicalToolkit):
    TOOLS_CLASS = AuditedPhysicalTools

    def __init__(self, *args, **kwargs):
        self.backend_receipts = []
        super().__init__(*args, _branch_lifecycle=False, **kwargs)
        # Support published Physical runtimes without the optional TOOLS_CLASS hook.
        if not isinstance(self._globals["tools"], AuditedPhysicalTools):
            self._globals["tools"] = AuditedPhysicalTools(self)
        self.action_api = Actions(self, "transit")
        self._globals["robot"] = self.action_api

    def get_tools_spec(self):
        return [
            spec(
                "python",
                "Action: execute Python in a persistent namespace. "
                "Multiple top-level functions, loops and statements are allowed. "
                "Use the Physical robot, tools, workspace, np, math, print and display APIs. "
                "Observation and Reasoning belong in the assistant reply body.",
                {"code": {"type": "string"}},
            ),
            spec(
                "complete",
                "End this rollout; summary is a claim, native evaluation decides success.",
                {"summary": {"type": "string"}},
            ),
        ]

    def execute_tool(self, name, args):
        if name == "complete":
            self.finish = dict(summary=args["summary"])
            return ArmResult(dict(completed=True, summary=args["summary"]))
        if name != "python":
            return ArmResult(dict(exception="Unknown tool: " + name))
        self.backend_receipts = []
        code = args.get("code", "")
        stdout, stderr = io.StringIO(), io.StringIO()
        error = None
        episode_finished = None
        start = len(self.robo._ledger)
        self.action_api._fault = False
        self.action_api._motion_requested = False
        self.action_api._checkpoint = None
        self.pending = {"affected_objects": None}
        before = self.capture("before coding cell")
        self._inspection_sources = {before}
        self._mode = "action"
        try:
            tree = ast.parse(code)
            denied = blocked_names(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                    denied.append(node.attr)
                if isinstance(node, ast.Name) and node.id in (
                    "robo",
                    "getattr",
                    "setattr",
                ):
                    denied.append(node.id)
                if isinstance(node, (ast.Yield, ast.YieldFrom)):
                    raise ValueError(
                        "End the cell to inspect feedback; generator checkpoints are not this mode's execution boundary"
                    )
            if denied:
                raise PermissionError(
                    "unavailable capability: " + ", ".join(sorted(set(denied)))
                )
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                exec(compile(tree, "<rollout-cell>", "exec"), self._globals)
            if self.action_api._fault:
                raise RuntimeError(
                    "code swallowed a controller fault; inspect the execution feedback"
                )
        except EpisodeFinished as exc:
            if exc.reason not in ("terminated", "truncated"):
                raise
            episode_finished = exc.reason
        except Exception:
            error = traceback.format_exc(limit=5)
        finally:
            self._mode = "idle"
            self.pending = None
        commands = [
            plain(row) for row in self.robo._ledger.records[start:] if row.stateful
        ]
        after = self.capture("after coding cell")
        result = dict(
            stdout=stdout.getvalue(),
            stderr=stderr.getvalue(),
            exception=error,
            episode_finished=episode_finished,
            backend_receipts=list(self.backend_receipts),
            before=before,
            after=after,
            commands=commands,
            execution_issue=execution_issue(commands),
            workspace=self.store.model_status(),
        )
        # A displayed value that is not an image (e.g. display(None)) is reported to the
        # model instead of escaping as an infrastructure failure after the cell ran.
        images, display_errors = [], []
        for index, value in enumerate(self._displayed):
            try:
                images.append(_to_png(value))
            except Exception as exc:
                display_errors.append(
                    f"display item {index} is not an image ({type(value).__name__}): {type(exc).__name__}"
                )
        if display_errors:
            result["display_errors"] = display_errors
        self._displayed = []
        # tools.show directly appends to _displayed; no automatic extra views.
        self.store.flush()
        return ArmResult(result, images)
