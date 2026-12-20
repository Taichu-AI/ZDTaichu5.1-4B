"""Opt-in privileged teacher requests with an exact, separate public projection.

No simulator imports/calls. The public projection is a provenance artifact, never
an assertion that a target is independent of the teacher's additional input.
"""

import copy
import hashlib
import json
from pathlib import Path

from .contracts import write_json
from .judge_feedback import checkpoint_feedback
from .judge_privileged import (
    read_bound,
    numeric,
    digest,
    private_transport_directory,
    seal_private_logs,
)

PROTOCOL = "privileged-v1"
INSTRUCTION = (
    "Private teacher channel, not public observations. Use only the CURRENT recorded native state below. "
    "Keep exactly the ordinary Observation / Reasoning / python tool-call format. Do not mention GT, Judge, "
    "private evidence, recovery guidance, or a privileged coordinate source in public output. Do not claim "
    "you saw something from RGB that is only privately recorded. When a public premise is needed, first "
    "obtain it using the ordinary public measurement tools. Your original assistant output is preserved; "
    "a later automatic review must withhold any turn with private references or unsupported dependency. "
    "Numeric state is not functional-point geometry or an unrecorded threshold. Unknown stays unknown."
)


def current_evidence(cp, task):
    """Fail closed on missing current record. No terminal outcome is fabricated."""
    scene = cp.get("private_scene_snapshot") or {}
    diag = cp.get("private_native_diagnostics") or {}
    if scene.get("available") is not True:
        raise ValueError("privileged teacher requires a current private snapshot")
    sp = Path(scene["path"])
    dp = sp.with_suffix(".criteria.private.json")
    if Path(diag.get("path", "")) != dp:
        raise ValueError("current snapshot/criteria path mismatch")
    state = read_bound(sp, scene.get("sha256"))
    criteria = read_bound(dp, diag.get("sha256"))
    if (
        state.get("schema")
        not in ("physical-scene-branch-v2", "physical-scene-branch-v3-fluid")
        or state.get("task") != task
        or criteria.get("task") != task
        or type(cp.get("native_step")) is not int
        or cp["native_step"] < 0
        or criteria.get("native_step") != cp["native_step"]
        or diag.get("native_step") != cp["native_step"]
        or diag.get("checkpoint_index") != cp["index"]
        or criteria.get("official_success_override") is not False
    ):
        raise ValueError("current private evidence identity/time mismatch")
    feedback = checkpoint_feedback(cp)
    if not feedback["available"]:
        raise ValueError("current native predicate record unavailable")
    facts = []
    for collection, fields in [
        ("bodies", ("position", "orientation", "linear_velocity", "angular_velocity")),
        (
            "articulations",
            (
                "position",
                "orientation",
                "linear_velocity",
                "angular_velocity",
                "joint_positions",
                "joint_velocities",
            ),
        ),
    ]:
        for name, data in state.get(collection, {}).items():
            for field in fields:
                value = data.get(field)
                if numeric(value):
                    facts.append(
                        dict(
                            object=name,
                            field=field,
                            value=value,
                            source_pointer=[collection, name, field],
                        )
                    )
    if not facts:
        raise ValueError("current snapshot has no admitted recorded numeric state")
    return dict(
        schema="current-teacher-native-evidence-v1",
        audience="teacher_only",
        task=task,
        checkpoint_index=cp["index"],
        native_step=cp["native_step"],
        snapshot_sha256=scene["sha256"],
        criteria_sha256=diag["sha256"],
        checkpoint_sha256=digest(cp),
        facts=facts,
        current_predicates=feedback["conditions"],
        native_group_logic=feedback["native_group_logic"],
        historical_stage="unknown",
        historical_trigger_result="unknown",
        predicate_measurements="unknown",
        predicate_thresholds="unknown",
        pose_convention="world pose/velocity; quaternion and joint order remain native",
    )


class TeacherChannel:
    """Transport boundary captures the actual materialized public window.

    Disable native-output replay only for this opt-in protocol: appending a private
    message changes assistant indices, so len(messages)-keyed cache is unsafe.
    """

    def __init__(self, transport, root, task, notes):
        self.transport = transport
        self.root = Path(root)
        self.task = str(task)
        self.private = self.root / "teacher-private"
        self.private.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.private.chmod(0o700)
        self.log_root = private_transport_directory(transport)
        self.records = []
        self.pending = None
        write_json(
            self.private / "historical-context.json",
            dict(
                audience="teacher_only",
                not_current_state=True,
                context=notes,
                wire_injected=False,
            ),
        )
        (self.private / "historical-context.json").chmod(0o600)

    def __getattr__(self, name):
        return getattr(self.transport, name)

    def messages(self, public_messages, cp, decision_index):
        evidence = current_evidence(cp, self.task)  # must run before any provider call
        private_message = dict(
            role="user",
            content=INSTRUCTION
            + "\n"
            + json.dumps(evidence, ensure_ascii=False, allow_nan=False),
        )
        self.pending = dict(
            original_message_index=len(public_messages),
            decision_index=decision_index,
            checkpoint_index=cp["index"],
            native_step=cp["native_step"],
            private_message=private_message,
        )
        return copy.deepcopy(public_messages) + [private_message]

    def __call__(self, url, body, timeout):
        if (
            self.pending is None
            or body["messages"][-1] != self.pending["private_message"]
        ):
            raise ValueError("teacher wire/public projection boundary mismatch")
        public = copy.deepcopy(body)
        public["messages"] = public["messages"][:-1]
        number = len(self.records) + 1
        public_path = self.root / "public-requests" / ("%04d.json" % number)
        wire_path = self.private / ("%04d.wire.json" % number)
        write_json(public_path, public)
        write_json(wire_path, body)
        wire_path.chmod(0o600)
        record = {k: v for k, v in self.pending.items() if k != "private_message"}
        record.update(
            schema="teacher-public-request-projection-v1",
            evidence_protocol=PROTOCOL,
            protocol_sha256=hashlib.sha256(INSTRUCTION.encode()).hexdigest(),
            public_request_path=str(public_path.resolve()),
            public_request_sha256=hashlib.sha256(public_path.read_bytes()).hexdigest(),
            wire_request_path=str(wire_path.resolve()),
            wire_request_sha256=hashlib.sha256(wire_path.read_bytes()).hexdigest(),
            tools_sha256=digest(public["tools"]),
            public_messages_sha256=digest(public["messages"]),
            teacher_extra_input=True,
            teacher_full_input_equals_public=False,
            training_ready=False,
            requires_automatic_dependency_review=True,
            native_output_cache="disabled",
        )
        self.records.append(record)
        self.pending = None
        cache = getattr(self.transport, "outputs", None)
        if cache is not None:
            cache.clear()
        try:
            return self.transport(url, body, timeout)
        finally:
            if cache is not None:
                cache.clear()
            seal_private_logs(self.log_root)

    def target(self, reply):
        if self.records:
            self.records[-1]["target_sha256"] = digest(reply)
            self.records[-1]["target_hash_kind"] = "canonical_original_assistant_json"

    def finalize(self, trajectory_path):
        sha = hashlib.sha256(Path(trajectory_path).read_bytes()).hexdigest()
        # This is a provenance projection, not a training approval.
        write_json(
            self.root / "teacher-public-projection.json",
            dict(
                schema="teacher-public-projection-manifest-v1",
                source_trajectory_sha256=sha,
                evidence_protocol=PROTOCOL,
                teacher_conditioned=True,
                teacher_full_input_equals_public=False,
                training_ready=False,
                requests=self.records,
            ),
        )

    def close(self):
        try:
            self.transport.close()
        finally:
            seal_private_logs(self.log_root)
