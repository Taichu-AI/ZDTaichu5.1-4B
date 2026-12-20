"""Recorded boundary evidence and auditable Judge output, never hidden task truth."""

AUDIT_TEXT_FIELDS = (
    "candidate_comparison",
    "counterfactual_test",
    "remaining_work",
    "budget_feasibility",
)
AUDIT_STATUS_FIELDS = ("repair_feasibility", "recovery_feasibility")


def audit_properties():
    return {
        **{k: dict(type="string") for k in AUDIT_TEXT_FIELDS},
        **{
            k: dict(type="string", enum=["plausible", "unknown", "insufficient"])
            for k in AUDIT_STATUS_FIELDS
        },
    }


def validate_audit(value):
    """Check presence, not whether a proposed causal or feasibility claim is true."""
    for key in AUDIT_TEXT_FIELDS:
        if not isinstance(value.get(key), str) or not value[key].strip():
            raise ValueError("nonempty Judge audit required: " + key)
    for key in AUDIT_STATUS_FIELDS:
        if value.get(key) not in ("plausible", "unknown", "insufficient"):
            raise ValueError(key + " must be plausible/unknown/insufficient")
    return value


def boundary_ledger(checkpoints, limit):
    """Only report observed counters; missing/inconsistent counters stay unknown."""
    rows = []
    valid_limit = type(limit) is int and limit >= 0
    for index, cp in enumerate(checkpoints):
        step = cp.get("native_step")
        valid = valid_limit and type(step) is int and 0 <= step <= limit
        rows.append(
            dict(
                after_cell=index,
                native_step=step,
                native_step_limit=limit,
                native_steps_remaining=limit - step if valid else None,
                replay_available=cp.get("replay_available"),
                namespace_available=cp.get("namespace_available"),
                replay_reason=cp.get("replay_reason"),
            )
        )
    return rows


def audit_context(session, trajectory):
    return dict(
        interpretation="Recorded counters and checkpoint eligibility only. Replay availability does not certify successful reconstruction. Unknown is not zero. Feasibility estimates are hypotheses, not native task truth.",
        archive_state_integrity=trajectory.get("archive_state_integrity"),
        termination=trajectory.get("termination"),
        elapsed_s=trajectory.get("elapsed_s"),
        boundaries=boundary_ledger(
            session.checkpoints, getattr(session.card, "max_env_steps", None)
        ),
    )
