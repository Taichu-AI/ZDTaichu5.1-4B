"""Opt-in recorded privileged evidence. Pure file reader; no native imports/calls.

SHA proves record integrity, not predicate causality. Only the Judge consumes this
module's evidence and private diagnosis. Public guidance is a closed projection.
"""

import hashlib
import json
import math
from pathlib import Path

from .judge_feedback import checkpoint_feedback

PROTOCOL = "privileged-v2"
JUDGE_V2_INSTRUCTION = (
    "Private recorded evidence for Judge only. Cite causal_evidence_refs using supplied evidence_id values. "
    "Select the consequential unresolved error after considering later corrections across the complete trajectory. "
    "Numerical state and predicate failure are not causal labels. Repair and recovery boundaries are independent; "
    "do not select an earlier point merely for more budget. Missing thresholds or geometry stay unknown. "
    "Do not infer historical native stages from current predicate leaves."
)


def effective_judge_system(base_prompt, protocol="legacy"):
    if protocol == "legacy":
        return base_prompt
    # Keep shared causal/chronology guidance, replace the legacy redundant output
    # audit and public-diagnostic instructions with the private v2 contract.
    text = base_prompt.split("Before selecting boundaries, perform a compact")[0]
    text = text.replace(
        "repair_reason and repair_state (the\n  actually observed PRE-cell state)",
        "repair_reason using the recorded PRE-cell state",
    )
    text = text.replace(
        "recovery_reason and recovery_state (the actually observed POST-cell state)",
        "recovery_reason using the recorded POST-cell state",
    )
    return text + (
        "\nSubmit only fields in the tool schema. cause should connect the selected decision, "
        "recorded consequence and final unmet requirement. later_correction_check must account for "
        "subsequent correction and counterevidence. Explain each boundary in its own reason; "
        "do not repeat the diagnosis in multiple audit fields. Cite supplied private facts using "
        "causal_evidence_refs, and public decisions using evidence_steps. All diagnosis text is "
        "Judge-only; the Debugger receives only selected boundaries and original public records. "
        "If evidence is insufficient, call inconclusive. Native completion alone certifies success."
    )


def effective_judge_prompt_sha256(base_prompt, protocol="legacy"):
    text = effective_judge_system(base_prompt, protocol)
    if protocol == PROTOCOL:
        text += "\n" + JUDGE_V2_INSTRUCTION
    return hashlib.sha256(text.encode()).hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def read_bound(path, checksum):
    raw = Path(path).read_bytes()
    if not checksum or hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("record SHA mismatch")
    return json.loads(raw)


def numeric(value):
    if type(value) in (int, float):
        return math.isfinite(value)
    return isinstance(value, list) and bool(value) and all(numeric(v) for v in value)


def recorded_evidence(checkpoints, trajectory, identity):
    """Each usable boundary binds task, sidecar time, host index and both SHAs.

    Snapshot v2 has no own native_step/seed: the host checkpoint and same-stem
    timed criteria sidecar are its recorded binding, never invented provenance.
    Geometry cannot reconstruct functional-point predicates or missing thresholds.
    """
    out = dict(
        schema="judge-recorded-privileged-evidence-v2",
        protocol=PROTOCOL,
        audience="judge_only",
        identity=identity,
        source_sha256=digest(trajectory),
        source_hash_kind="canonical_trajectory_json",
        checkpoint_sequence_sha256=digest(checkpoints),
        boundaries=[],
        interpretation="Current recorded states and predicate leaves are facts, not causal labels. Native historical stages and trigger history remain unknown. Missing measurements/thresholds remain unknown. Numeric rigid state does not imply functional-point geometry or predicate satisfaction.",
    )
    native = trajectory.get("result", {}).get("native_outcome") or {}
    source_identity_valid = all(
        native.get(k) == identity.get(v) and identity.get(v) is not None
        for k, v in [
            ("task_name", "task"),
            ("layout", "layout"),
            ("eval_seed", "eval_seed"),
        ]
    )
    for index, cp in enumerate(checkpoints):
        row = dict(
            after_cell=cp.get("index"),
            native_step=cp.get("native_step"),
            available=False,
            status="unknown",
            facts=[],
        )
        out["boundaries"].append(row)
        try:
            if (
                not source_identity_valid
                or cp.get("index") != index
                or len(checkpoints) != len(trajectory["steps"]) + 1
            ):
                raise ValueError("source/checkpoint identity mismatch")
            if index and (
                trajectory["steps"][index - 1].get("index") != index
                or trajectory["steps"][index - 1].get("native_step")
                != cp.get("native_step")
            ):
                raise ValueError("trajectory/checkpoint step mismatch")
            scene = cp["private_scene_snapshot"]
            diag = cp["private_native_diagnostics"]
            sp = Path(scene["path"])
            dp = sp.with_suffix(".criteria.private.json")
            if scene.get("available") is not True or Path(diag["path"]) != dp:
                raise ValueError("snapshot/sidecar binding absent")
            snapshot = read_bound(sp, scene["sha256"])
            criteria = read_bound(dp, diag["sha256"])
            if (
                snapshot.get("schema")
                not in ("physical-scene-branch-v2", "physical-scene-branch-v3-fluid")
                or snapshot.get("task") != identity["task"]
                or criteria.get("task") != identity["task"]
                or criteria.get("native_step") != cp.get("native_step")
                or type(cp.get("native_step")) is not int
                or diag.get("native_step") != cp["native_step"]
                or diag.get("checkpoint_index") != cp["index"]
                or criteria.get("official_success_override") is not False
            ):
                raise ValueError("record identity/time mismatch")
            feedback = checkpoint_feedback(cp)
            if not feedback["available"]:
                raise ValueError("predicate sidecar unavailable or invalid")
            row.update(
                available=True,
                status="recorded",
                snapshot_sha256=scene["sha256"],
                criteria_sha256=diag["sha256"],
                current_predicates=feedback["conditions"],
                native_group_logic=feedback["native_group_logic"],
                historical_stage="unknown",
                historical_trigger_result="unknown",
                predicate_measurements="unknown",
                predicate_thresholds="unknown",
            )
            # Closed schema: no arbitrary strings, control targets, workspace or
            # unregistered custom measurements can enter the privileged channel.
            for collection, fields in (
                (
                    "bodies",
                    ("position", "orientation", "linear_velocity", "angular_velocity"),
                ),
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
            ):
                for name, data in snapshot.get(collection, {}).items():
                    for field in fields:
                        value = data.get(field)
                        if numeric(value):
                            pointer = [collection, name, field]
                            row["facts"].append(
                                dict(
                                    evidence_id="cp%d:%s"
                                    % (cp["index"], digest(pointer)),
                                    kind="recorded_native_state",
                                    object=name,
                                    field=field,
                                    value=value,
                                    source_pointer=pointer,
                                    source_sha256=scene["sha256"],
                                    frame="world"
                                    if field
                                    in (
                                        "position",
                                        "orientation",
                                        "linear_velocity",
                                        "angular_velocity",
                                    )
                                    else "native_joint_order",
                                    units={
                                        "position": "m",
                                        "orientation": "native_quaternion_order",
                                        "linear_velocity": "m/s",
                                        "angular_velocity": "rad/s",
                                    }.get(field, "native_joint_units"),
                                )
                            )
            for predicate in row["current_predicates"]:
                predicate["evidence_id"] = "cp%d:predicate:%s" % (
                    cp["index"],
                    predicate["condition_id"],
                )
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            row.update(
                available=False,
                status="unknown",
                facts=[],
                unknown_reason="recorded provenance or schema unavailable",
            )
    out["evidence_sha256"] = digest(out)
    return out


def evidence_ids(evidence):
    return {
        r["evidence_id"]
        for cp in evidence["boundaries"]
        if cp["available"]
        for r in cp["facts"] + cp["current_predicates"]
    }


def validate_refs(diagnosis, evidence):
    refs = diagnosis.get("causal_evidence_refs")
    allowed = evidence_ids(evidence)
    if (
        not isinstance(refs, list)
        or not refs
        or any(not isinstance(r, str) or r not in allowed for r in refs)
    ):
        raise ValueError("causal_evidence_refs must cite supplied private evidence IDs")


def public_execution_record(diagnosis, evidence):
    """No Judge-authored string survives. Keep private prose only in judge.json.

    Constants retain old downstream contract compatibility; never copy model text
    into guidance, skill producers or source messages, even include_advice=True.
    """
    keys = (
        "status",
        "repair_before_step",
        "recovery_after_step",
        "error_step",
        "recover_after_step",
        "rollback_after_step",
        "evidence_steps",
    )
    public = {k: diagnosis[k] for k in keys}
    public.update(
        judge_evidence_protocol=PROTOCOL,
        audience="execution_boundary_only",
        judge_source_sha256=evidence["source_sha256"],
        judge_evidence_sha256=evidence["evidence_sha256"],
    )
    for k in (
        "cause",
        "evidence",
        "repair_goal",
        "verification",
        "recovery_plan",
        "final_failure",
        "causal_chain",
        "later_correction_check",
        "counterevidence",
        "repair_reason",
        "repair_state",
        "recovery_reason",
        "recovery_state",
    ):
        public[k] = (
            "Private Judge diagnosis withheld; inspect recorded public execution evidence."
        )
    public.update(
        confidence=diagnosis["confidence"], recoverable=diagnosis["recoverable"]
    )
    return public


def public_guidance(original, diagnosis, route):
    """Closed public execution projection: only original Actor evidence and ints."""
    selected = diagnosis[
        "repair_before_step" if route == "repair" else "recovery_after_step"
    ]
    step = original["steps"][selected - 1]
    return dict(
        schema="debugger-public-execution-evidence-v2",
        audience="debugger",
        route=route,
        selected_step=selected,
        recorded_failed_decision={
            k: step[k] for k in ("code", "result", "public_response", "native_step")
        },
        original_native_outcome=original["result"],
        instruction="Inspect this recorded decision and its before/after images. Use observed execution evidence to complete the original task. The selected boundary is an unverified hypothesis.",
    )


def validate_private_diagnosis(value, trajectory, evidence):
    """Validate references and independent boundaries, never certify causality."""
    count = len(trajectory["steps"])
    for key in ("repair_before_step", "recovery_after_step"):
        if type(value.get(key)) is not int or not 1 <= value[key] <= count:
            raise ValueError("invalid recorded boundary: " + key)
    for key in ("cause", "later_correction_check", "repair_reason", "recovery_reason"):
        if not isinstance(value.get(key), str) or not value[key].strip():
            raise ValueError("missing private diagnosis: " + key)
    refs = value.get("evidence_steps")
    if (
        not isinstance(refs, list)
        or not refs
        or any(type(n) is not int or not 1 <= n <= count for n in refs)
    ):
        raise ValueError("invalid public step references")
    if any(value[k] not in refs for k in ("repair_before_step", "recovery_after_step")):
        raise ValueError("both boundaries must be supported by recorded steps")
    if value.get("confidence") not in ("high", "medium") or value.get(
        "recoverable"
    ) not in ("yes", "uncertain", "no"):
        raise ValueError("unsupported confidence/recoverability")
    validate_refs(value, evidence)
    return dict(
        value,
        schema="judge-private-causal-diagnosis-v2",
        audience="judge_only",
        status="unverified_diagnosis",
        error_step=value["repair_before_step"],
        recover_after_step=value["recovery_after_step"],
        rollback_after_step=value["repair_before_step"] - 1,
    )


def private_transport_directory(transport):
    """Seal logger parent before requests, avoiding a process-global umask.

    Both supported transports log beneath root/out. Refuse an unknown logger
    contract before any privileged provider call instead of silently exposing it.
    """
    root = getattr(transport, "root", None) or getattr(transport, "out", None)
    if root is None:
        raise ValueError(
            "privileged Judge requires an isolated root/out transport log directory"
        )
    root = Path(root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    root.chmod(0o700)
    return root


def seal_private_logs(root):
    for path in Path(root).rglob("*"):
        if path.is_file():
            path.chmod(0o600)
        elif path.is_dir():
            path.chmod(0o700)
