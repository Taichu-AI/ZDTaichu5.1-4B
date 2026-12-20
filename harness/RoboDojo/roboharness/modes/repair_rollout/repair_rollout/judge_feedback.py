"""Explicit Judge-only projection. Never attach this to Actor/Debugger messages.

The full private diagnostic record stays private. This function admits only
predicate identity and pass/fail/unknown, with hashes for host-side provenance.
It does not read physics or fabricate diagnostics for historical checkpoints.
"""

import hashlib
import json
from pathlib import Path

STATUSES = {"pass", "fail", "unknown"}
IDENTITY_KEYS = {
    "label",
    "label_A",
    "label_B",
    "labels",
    "point_A",
    "point_B",
    "arm_tag",
    "line_A",
    "line_B",
}


def _identity(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return value
    return None


def _logic(node, condition_ids):
    """Retain original AND/OR structure using leaf references, never raw arguments."""
    if not isinstance(node, dict):
        return {"status": "unknown"}
    if node.get("condition_id") in condition_ids:
        return dict(condition_id=node["condition_id"])
    if node.get("operator") in ("and", "or") and isinstance(node.get("children"), list):
        return dict(
            operator=node["operator"],
            children=[_logic(child, condition_ids) for child in node["children"]],
        )
    return {"status": "unknown"}


def checkpoint_feedback(checkpoint):
    """Missing/broken provenance returns unknown; raw private fields never pass."""
    out = dict(
        after_cell=checkpoint["index"],
        native_step=checkpoint.get("native_step"),
        available=False,
        status="unknown",
    )
    snapshot = checkpoint.get("private_scene_snapshot") or {}
    if not snapshot.get("available"):
        return out
    path = Path(snapshot["path"]).with_suffix(".criteria.private.json")
    try:
        raw = path.read_bytes()
        record = json.loads(raw)
        metadata = checkpoint.get("private_native_diagnostics") or {}
        digest = hashlib.sha256(raw).hexdigest()
        if not metadata.get("sha256") or metadata["sha256"] != digest:
            return out
        if (
            record.get("schema") != "private-native-condition-diagnostics-v1"
            or not record.get("private")
            or record.get("model_visible") is not False
            or record.get("dynamic_coordinates_included") is not False
            or record.get("native_step") != checkpoint.get("native_step")
            or not record.get("available")
        ):
            return out
        conditions = []
        for row in record.get("conditions", []):
            identity = {
                key: clean
                for key, value in row.get("identity", {}).items()
                if key in IDENTITY_KEYS and (clean := _identity(value)) is not None
            }
            conditions.append(
                dict(
                    condition_id=row["condition_id"],
                    predicate=row["predicate"],
                    identity=identity,
                    role=row.get("role"),
                    group=row.get("group"),
                    status=row["status"]
                    if row.get("status") in STATUSES
                    else "unknown",
                )
            )
        condition_ids = {row["condition_id"] for row in conditions}
        groups = [
            dict(
                index=g["index"],
                kind=g["kind"],
                requirements=_logic(g.get("requirements"), condition_ids),
                trigger_conditions=_logic(g.get("trigger_conditions"), condition_ids),
                historical_trigger_result="unknown",
            )
            for g in record.get("groups", [])
        ]
        out.update(
            available=True,
            coverage=record.get("coverage"),
            conditions=conditions,
            native_group_logic=groups,
            historical_trigger_result="unknown",
            evidence_sha256=digest,
        )
        return out
    except (OSError, ValueError, KeyError, TypeError):
        return out


def judge_feedback(checkpoints):
    return dict(
        schema="judge-native-condition-feedback-v1",
        audience="judge_only",
        authorization="User authorized per-condition pass/fail/unknown feedback.",
        interpretation=(
            "Current native predicate leaves, not official historical stage "
            "or causal labels. Unknown is not failure. Rising-edge trigger history is "
            "unknown. No object coordinates or numeric measurements are supplied. "
            "Use RGB/action chronology to establish a supported causal contributor."
        ),
        boundaries=[checkpoint_feedback(cp) for cp in checkpoints],
    )
