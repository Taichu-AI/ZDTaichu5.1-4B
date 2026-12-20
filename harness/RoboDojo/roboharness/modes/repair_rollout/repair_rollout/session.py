"""RoboDojo session and verified native-command-prefix reconstruction."""

import copy
import hashlib
import json
from pathlib import Path
import time
import os
import io

import numpy as np
from PIL import Image
from pyrualean.hosts import xpolicylab_robodojo_rgb as host
from pyrualean.hosts.robodojo_native import NativeBackend
from pyrualean.hosts.physical_snapshot import state_error
from pyrualean.robodojo_xpl_rgb_physical import RobodojoPhysicalRobot
from pyrualean.physical.system import replay
from pyrualean.physical.system.branch import compare_rgb
from pyrualean.physical.system.workspace import plain

from .cells import CellToolkit
from . import namespace
from .contracts import write_json
from .infrastructure import InfrastructureError
from .checkpoint import restart_unavailable, verified_snapshot, require_endpoint_restore
from .efficiency import phase, timed


class WarmSession:
    """One opt-in, owned native-zero child at its FINAL evidence path.

    Uses ordinary host.boot, including host/GPU lifetime permits. No relocation,
    policy execution or shortcut around Session restore/preflight/native gates.
    """

    def __init__(self, directory, cell, boot_options):
        from pyrualean.physical.system.prewarm import FreshChild

        if (
            not os.environ.get("ROBOHARNESS_NATIVE_START_PERMIT_DIR")
            or int(os.environ.get("ROBOHARNESS_NATIVE_MAX_STARTING_PER_HOST", "2")) > 2
            or not os.environ.get("ROBOHARNESS_PHYSICAL_GPU_PERMIT_DIR")
        ):
            raise ValueError(
                "prewarm requires ordinary GPU lifetime and host<=2 startup permits"
            )
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=False)
        self.cell, self.boot_options = cell, copy.deepcopy(boot_options)
        self.child = FreshChild(
            lambda path, cancelled: host.boot(
                cell, path, should_cancel=cancelled, **boot_options
            ),
            self.root / "native",
        )

    def take(self, directory, cell, boot_options):
        if (
            Path(directory) != self.root
            or cell != self.cell
            or boot_options != self.boot_options
        ):
            raise ValueError("prewarm ownership/identity mismatch")
        return self.child.take(lambda: None)

    def close(self):
        receipt = self.child.close()
        write_json(self.root / "prewarm.json", receipt)
        if not receipt.get("cleanup_thread_finished") or receipt.get("cleanup_error"):
            raise InfrastructureError("prewarm retirement unresolved")


class RestoreError(RuntimeError):
    pass


class Session:
    def __init__(
        self,
        directory,
        cell,
        boot_options,
        *,
        parent=None,
        checkpoint=None,
        capture_private_snapshots=False,
        trace=None,
        prewarmed=None,
        skill_only=False,
    ):
        self.root = Path(directory)
        if prewarmed is None:
            self.root.mkdir(parents=True, exist_ok=False)
        elif prewarmed.root != self.root:
            raise ValueError("prewarm final path mismatch")
        self.trace = trace
        self.native = None
        self.daemons = []
        self.checkpoints = []
        self.restore_receipt = {
            "verified": parent is None,
            "method": "initial_native_scene",
        }
        self.closed = False
        self.checkpoint_publisher = None
        if os.environ.get("ROBOHARNESS_CHECKPOINT_LOCAL_ROOT"):
            from .checkpoint_io import CheckpointPublisher

            self.checkpoint_publisher = CheckpointPublisher(
                self.root, os.environ["ROBOHARNESS_CHECKPOINT_LOCAL_ROOT"]
            )
        self.capture_private_snapshots = capture_private_snapshots
        self.cell, self.boot_options = cell, boot_options
        try:
            if capture_private_snapshots:
                require_endpoint_restore(replay.restore)
            # Reject unavailable/terminal boundaries before paying for boot.
            if parent is not None:
                cp = parent.checkpoints[checkpoint]
                reason = restart_unavailable(cp, parent.native._physical_replay)
                if reason:
                    raise RestoreError("restart boundary unavailable: " + reason)
                if verified_snapshot(cp) is not None:
                    require_endpoint_restore(replay.restore)
            with phase(self, "native_startup_or_prewarm_claim", source=str(self.root)):
                self.native, self.daemons = (
                    host.boot(cell, self.root / "native", **boot_options)
                    if prewarmed is None
                    else prewarmed.take(self.root, cell, boot_options)
                )
            self.env = self.native._primitives.env
            self.card = host.dump_card(self.native, cell, self.root)
            self.robot = RobodojoPhysicalRobot(
                NativeBackend(self.native), primitives="no-vla"
            )
            toolkit = CellToolkit
            if skill_only:
                from .skill_only import SkillOnlyToolkit

                toolkit = SkillOnlyToolkit
            self.kit = toolkit(
                self.robot,
                arm="cells",
                workspace=self.root / "workspace",
                images="on-demand",
                feedback="pure",
            )
            if skill_only:
                self.kit.store.task_name = cell.task
                self.kit.skill_source = dict(
                    task=cell.task,
                    layout=cell.seed,
                    eval_seed=boot_options["eval_seed"],
                )
            if parent is not None:
                self._restore(parent, checkpoint)
            self.capture_checkpoint()
            self.runtime_preflight()
            if os.environ.get("ROBOHARNESS_REQUIRE_NATIVE_CRITERIA") == "1":
                from .judge_feedback import checkpoint_feedback

                initial = self.checkpoints[0]
                feedback = checkpoint_feedback(initial)
                if (
                    not initial.get("private_scene_snapshot", {}).get("available")
                    or not feedback.get("available")
                    or not feedback.get("conditions")
                ):
                    raise InfrastructureError(
                        "private snapshot/condition evidence unavailable before model admission"
                    )
            outcome = self.env.bridge.over
            write_json(
                self.root / "initial-native-evidence.json",
                dict(
                    phase="after_restore_before_policy",
                    native_step=self.env.get_status().get("step"),
                    episode_over=self.env.episode_over(),
                    official_native_verdict=plain(outcome),
                    official_success=outcome.get("success")
                    if isinstance(outcome, dict)
                    else None,
                    interpretation="No official verdict means unknown, never fabricated false.",
                    private=True,
                    model_visible=False,
                ),
            )
        except BaseException:
            self.close()
            raise

    @timed("tool_service_preflight")
    def runtime_preflight(self):
        """Exercise real planner, segmentation and RGB depth before any model call."""
        before = self.env.get_status().get("step")
        report = dict(
            passed=False,
            native_step_before=before,
            perception_services_verified=False,
            checks=[
                "current RGB/state",
                "cuRobo current-TCP preview",
                "SAM3 inference",
                "DA3 calibrated three-view inference",
            ],
            limitations=[
                "Service execution verified, not task feasibility or perception accuracy."
            ],
        )
        try:
            from .native_health import audit_native_log

            report["native_physics_log"] = audit_native_log(
                self.root / "native/robodojo_eval_client.log"
            )
            if not report["native_physics_log"]["passed"]:
                raise InfrastructureError(
                    "native rigid-body hierarchy errors; quarantine scene before model calls"
                )
            checkpoint = self.checkpoints[-1]
            if not checkpoint["images"] or not checkpoint["state"]:
                raise InfrastructureError("initial RGB/state is unavailable")
            arm = self.robot.state().arm("right")
            # Direct backend preview avoids adding synthetic Actor evidence/plans.
            receipt = self.kit._globals["tools"]._motion.check(
                arm.tcp_pos, arm="right", pitch=arm.pitch, yaw=arm.yaw, roll=arm.roll
            )
            report["curobo"] = plain(receipt)
            if receipt.get("status") not in ("plan_found", "no_plan_found"):
                raise InfrastructureError(
                    "cuRobo preflight unavailable: "
                    + str(receipt.get("error", receipt.get("status")))
                )
            perception = self.kit._globals["tools"]._tools
            segmentation = perception.segment("object", camera="cam_head")
            # No-match is a valid SAM response, not a deployment failure.
            report["sam3"] = dict(
                executed=True, found=bool(getattr(segmentation, "found", False))
            )
            depth = perception.estimate_depth("cam_head")
            report["da3"] = {
                key: plain(depth.get(key))
                for key in (
                    "valid",
                    "metric_scale_valid",
                    "shape",
                    "valid_fraction",
                    "reason",
                    "source",
                )
            }
            if not depth.get("valid") or not depth.get("metric_scale_valid"):
                raise InfrastructureError(
                    "DA3 preflight failed: " + str(depth.get("reason"))
                )
            report["perception_services_verified"] = True
            after = self.env.get_status().get("step")
            report["native_step_after"] = after
            if before != after:
                raise InfrastructureError(
                    "read-only preflight unexpectedly consumed native actions"
                )
            report["passed"] = True
        except Exception as exc:
            report["error"] = type(exc).__name__ + ": " + str(exc)
            raise InfrastructureError(report["error"]) from exc
        finally:
            write_json(self.root / "preflight.json", report)

    @timed("checkpoint_capture_and_io")
    def capture_checkpoint(self):
        number = len(self.checkpoints)
        directory = self.root / "checkpoints" / f"{number:04d}"
        directory.mkdir(parents=True)
        snapshot = self.capture_private_scene(number)
        obs = replay.observation(self.env)
        paths = {}
        for camera, pixels in obs["images"].items():
            path = directory / (camera + ".png")
            if self.checkpoint_publisher is None:
                Image.fromarray(pixels).save(path)
            else:
                buffer = io.BytesIO()
                Image.fromarray(pixels).save(buffer, format="PNG")
                self.checkpoint_publisher.submit(path, buffer.getvalue())
            paths[camera] = str(path.resolve())
        journal = self.native._physical_replay
        audit = replay.availability(self.native)
        entry = dict(
            index=number,
            native_step=self.env.get_status().get("step"),
            state=plain(obs["state"]),
            images=paths,
            replay_count=len(journal["actions"]),
            replay_available=audit["available"],
            replay_reason=audit["reason"],
            namespace_available=False,
            private_scene_snapshot=snapshot,
            workspace=copy.deepcopy(self.kit.store.data),
            grip_commands=copy.deepcopy(
                getattr(self.native._primitives, "_grip_commands", {})
            ),
            physical_state=json.loads((self.kit.store.root / "state.json").read_text()),
            motion_plans=copy.deepcopy(self.kit._globals["tools"]._plans),
            state_records=copy.deepcopy(self.native.state.records),
            workspace_files=[
                str(p.relative_to(self.kit.store.root))
                for p in self.kit.store.root.rglob("*")
                if p.is_file()
            ],
            snapshot_time=time.time(),
        )
        if snapshot.get("available"):
            criteria = Path(snapshot["path"]).with_suffix(".criteria.private.json")
            if criteria.is_file():
                entry["private_native_diagnostics"] = dict(
                    path=str(criteria),
                    sha256=hashlib.sha256(criteria.read_bytes()).hexdigest(),
                    checkpoint_index=number,
                    native_step=entry["native_step"],
                    private=True,
                )
        try:
            payload = namespace.dump(self.kit)
            if self.checkpoint_publisher is None:
                (directory / "namespace.pkl").write_bytes(payload)
                (directory / "namespace.pkl").chmod(0o600)
            else:
                self.checkpoint_publisher.submit(
                    directory / "namespace.pkl", payload, mode=0o600
                )
            entry.update(
                namespace_available=True,
                namespace_path=str(directory / "namespace.pkl"),
                namespace_sha256=hashlib.sha256(payload).hexdigest(),
            )
        except Exception as exc:
            entry["namespace_error"] = type(exc).__name__ + ": " + str(exc)
        if self.checkpoint_publisher is not None:
            with phase(
                self, "checkpoint_async_publication_fence", source=str(self.root)
            ):
                self.checkpoint_publisher.fence()
        write_json(directory / "checkpoint.json", entry)
        self.checkpoints.append(entry)
        return entry

    def capture_private_scene(self, number):
        """Capture complete scene state outside the agents' workspace.

        Old runtimes/unsupported scenes keep strict replay-only admission. A
        failed RPC is not an unsupported scene: propagate infrastructure errors.
        """
        if not getattr(self, "capture_private_snapshots", True):
            return dict(
                available=False,
                reason="private scene capture disabled for this session",
            )
        from pyrualean.hosts.physical_snapshot import SnapshotUnsupported

        control = getattr(self.env, "physical_control", None)
        terminal = getattr(self.env, "episode_over", lambda: False)()
        if not callable(control) or terminal:
            return dict(
                available=False,
                reason="native scene control unavailable or episode terminal",
            )
        before = self.env.get_status().get("step")
        directory = self.root / "native/repair-scene-private"
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory.chmod(0o700)
        path = directory / (
            f"{number:04d}.json" if isinstance(number, int) else str(number) + ".json"
        )
        try:
            # Fixed publication fence on source and child, never selected after
            # inspecting an image difference and never a physics step.
            refresh = getattr(self.env, "refresh_physical_observation", None)
            if callable(refresh):
                refresh()
            control("snapshot", path)
        except SnapshotUnsupported as exc:
            if self.env.get_status().get("step") != before:
                raise InfrastructureError(
                    "unsupported scene capture consumed native actions"
                ) from exc
            return dict(available=False, reason=str(exc))
        if self.env.get_status().get("step") != before:
            raise InfrastructureError("private scene capture consumed native actions")
        path.chmod(0o600)
        return dict(
            available=True,
            path=str(path.resolve()),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )

    @timed("ack_restore_and_workspace_io")
    def _restore(self, parent, index):
        cp = parent.checkpoints[index]
        journal = parent.native._physical_replay
        reason = restart_unavailable(cp, journal)
        if reason:
            raise RestoreError("restart boundary unavailable: " + reason)
        snapshot = verified_snapshot(cp)
        protocol = os.environ.get("ROBOHARNESS_RESTORE_VALIDATION_PROTOCOL", "legacy")
        from pyrualean.physical.system.approximate_task_state import (
            PROTOCOL,
            compare,
            tolerances,
        )

        if protocol not in ("legacy", PROTOCOL):
            raise RestoreError("unknown restore validation protocol")
        approximate = protocol == PROTOCOL
        limits = tolerances(
            position_m=os.environ.get("ROBOHARNESS_RESTORE_POSITION_M", ".02"),
            orientation_deg=os.environ.get("ROBOHARNESS_RESTORE_ORIENTATION_DEG", "10"),
            gripper_m=os.environ.get("ROBOHARNESS_RESTORE_GRIPPER_M", ".005"),
        )
        if approximate:
            from .checkpoint import approximate_identity_budget

            try:
                approximate_identity_budget(
                    parent, self.cell, self.boot_options, self.env.get_status()
                )
            except ValueError as exc:
                raise RestoreError(str(exc)) from exc
            if snapshot is None:
                raise RestoreError("approximate restore requires a source snapshot")
        endpoint = dict(
            state=cp["state"],
            images={
                k: np.asarray(Image.open(p)).copy() for k, p in cp["images"].items()
            },
        )
        count = cp["replay_count"]
        plan = dict(
            initial=journal["initial"],
            endpoint=endpoint,
            actions=copy.deepcopy(journal["actions"][:count]),
            max_replay_steps=journal["max_replay_steps"],
            replay_steps=count,
            replay_limit_config=journal["replay_limit_config"],
            replay_limit_basis=journal.get("replay_limit_basis"),
            available=True,
        )
        kwargs = {}
        if snapshot is not None:
            # Replay reconstructs evaluator history. Correction uses a COMPLETE
            # source snapshot; unchanged RGB/robot/step gates still apply.
            kwargs["endpoint_restore"] = lambda: self.env.physical_control(
                "restore", snapshot
            )
        if approximate:
            kwargs.update(validation_protocol=protocol, pose_tolerances=limits)
        receipt = replay.restore(self.env, plan, lambda: None, **kwargs)
        observed = replay.observation(self.env)
        alignment = compare_rgb(endpoint["images"], observed["images"])
        error = state_error(endpoint["state"], observed["state"])
        verified = (
            alignment["accepted"]
            and error <= 1e-4
            and self.env.get_status().get("step") == cp["native_step"]
        )
        approximate_report = None
        if approximate:
            current = self.capture_private_scene("restore-validation")
            if not current.get("available"):
                raise RestoreError(
                    "approximate restore requires current private scene evidence"
                )
            approximate_report = compare(
                json.loads(snapshot.read_bytes()),
                json.loads(Path(current["path"]).read_bytes()),
                limits=limits,
            )
            approximate_report["source_snapshot_sha256"] = hashlib.sha256(
                snapshot.read_bytes()
            ).hexdigest()
            approximate_report["current_snapshot"] = current
            # Current predicate statuses are compared, never treated as historical truth.
            source_criteria = snapshot.with_suffix(".criteria.private.json")
            current_criteria = Path(current["path"]).with_suffix(
                ".criteria.private.json"
            )
            if not source_criteria.is_file() or not current_criteria.is_file():
                approximate_report["current_predicate_agreement"] = (
                    "unknown: recorded evidence unavailable; pose gate applies"
                )
            else:
                left, right = (
                    json.loads(source_criteria.read_bytes()),
                    json.loads(current_criteria.read_bytes()),
                )
                progress = lambda x: [
                    (c.get("condition_id"), c.get("status"))
                    for c in x.get("conditions", [])
                ]
                binding = cp.get("private_native_diagnostics", {})
                bound = (
                    binding.get("sha256")
                    == hashlib.sha256(source_criteria.read_bytes()).hexdigest()
                )
                approximate_report["current_predicate_agreement"] = (
                    progress(left) == progress(right)
                    if bound
                    else "unknown: source criteria not checkpoint-bound"
                )
                approximate_report["criteria_sha256"] = dict(
                    source=hashlib.sha256(source_criteria.read_bytes()).hexdigest(),
                    current=hashlib.sha256(current_criteria.read_bytes()).hexdigest(),
                )
                # Near-boundary predicate flips and unknown leaves are diagnostic.
                # Only actually recorded explicit stage changes are a progress gate.
                if bound:
                    for field in ("stage_index", "task_stage", "completed_stages"):
                        if (
                            field in left
                            and field in right
                            and left[field] != right[field]
                        ):
                            approximate_report["failures"].append(
                                "recorded explicit task stage mismatch: " + field
                            )
            approximate_report["accepted"] = not approximate_report["failures"]
            verified = (
                approximate_report["accepted"]
                and receipt["final_pose"]["accepted"]
                and self.env.get_status().get("step") == cp["native_step"]
            )
        self.restore_receipt = dict(
            verified=bool(verified),
            source_checkpoint=index,
            native_step=cp["native_step"],
            alignment=alignment,
            max_robot_state_error=error,
            method=receipt.get("method", "full_acknowledged_native_prefix_replay"),
            details=receipt,
            evaluator_history="recomputed by native evaluator for every prefix action",
            limitation="RGB/proprioception consistency does not prove identical hidden contact/particle states",
        )
        if approximate:
            self.restore_receipt.update(
                validation_protocol=protocol,
                approximate_task_state=approximate_report,
                rgb_gate=False,
            )
        write_json(self.root / "restore.json", self.restore_receipt)
        if not verified:
            raise RestoreError(
                "reconstructed scene failed RGB/robot-state/native-step validation"
            )
        self.native.state.records = copy.deepcopy(cp["state_records"])
        for i in range(len(cp["state_records"])):
            source_dir = parent.native.state.root / f"{i:04d}"
            target_dir = self.native.state.root / f"{i:04d}"
            target_dir.mkdir(exist_ok=True)
            for path in source_dir.iterdir():
                if path.is_file():
                    (target_dir / path.name).write_bytes(path.read_bytes())
        # The last record reflects the reconstructed scene, not an imagined reset.
        self.native._primitives._last_obs = self.env.get_obs()
        if "grip_commands" in cp:
            self.native._primitives._grip_commands = copy.deepcopy(cp["grip_commands"])
        self.native.state.records[-1]["state"] = plain(observed["state"])
        # Copy only files already present at the selected boundary, not future evidence.
        for relative in cp["workspace_files"]:
            if relative in ("system_state.json", "state.json", "events.jsonl"):
                continue
            source = parent.kit.store.root / relative
            target = self.kit.store.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
        self.kit.store.data = copy.deepcopy(cp["workspace"])
        self.kit.store.skills = self.kit.store.data.setdefault("skills", {})
        if getattr(self.kit, "skill_only", False):
            from .skill_only import install

            install(self.kit)
        self.kit.store.flush()
        for key, value in cp["physical_state"].items():
            setattr(self.robot._physical, "_" + key, copy.deepcopy(value))
        self.robot._physical._save()
        payload = Path(cp["namespace_path"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != cp["namespace_sha256"]:
            raise RestoreError("Python checkpoint hash mismatch")
        namespace.restore(self.kit, payload)
        self.kit._globals["tools"]._plans = copy.deepcopy(cp["motion_plans"])

    @timed("native_completion")
    def conclude(self):
        self.native.conclude()
        outcome = self.env.bridge.over
        verified = (
            isinstance(outcome, dict)
            and type(outcome.get("success")) is bool
            and not outcome.get("abandoned")
            and not outcome.get("environment_error")
        )
        return dict(
            native_success=outcome.get("success") if verified else None,
            native_verified=bool(verified),
            native_outcome=outcome,
            native_steps=outcome.get("step")
            if verified
            else self.env.get_status().get("step"),
            last_observed_native_step=self.env.get_status().get("step"),
            restore_verified=self.restore_receipt["verified"],
        )

    @timed("native_cleanup")
    def close(self):
        if self.closed:
            return
        self.closed = True
        errors = []
        publisher = getattr(self, "checkpoint_publisher", None)
        if publisher is not None:
            try:
                publisher.close()
            except Exception as exc:
                errors.append(type(exc).__name__)
        if self.native is not None:
            try:
                self.native.close()
            except Exception as exc:
                errors.append(type(exc).__name__)
        for daemon in reversed(self.daemons):
            try:
                daemon.stop()
            except Exception as exc:
                errors.append(type(exc).__name__)
        write_json(
            self.root / "cleanup.json",
            dict(
                errors=errors,
                closed_at=time.time(),
                **(
                    dict(
                        checkpoint_publication=dict(
                            publisher.stats,
                            semantics="background time overlaps main worker; never add to exclusive phase sum",
                        )
                    )
                    if publisher is not None
                    else {}
                ),
            ),
        )
