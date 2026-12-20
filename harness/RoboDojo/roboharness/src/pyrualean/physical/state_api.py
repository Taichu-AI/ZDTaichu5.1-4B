"""Policy-facing state management. No sensing, tracking, or action execution here."""

import copy
import json
from dataclasses import asdict, is_dataclass


class WorkspaceState:
    """Explicit storage/read/update interface over the shared internal engine."""

    def __init__(self, engine):
        self._engine = engine

    def add_evidence(self, value, observation_ids, label="agent measurement"):
        """Store supplied data and source captures; this does not validate the measurement.

        Prefer executor.measure for executable provenance. Caller-supplied evidence
        remains labelled as such; adding it never confirms a physical relation.
        """
        engine = self._engine
        engine._assert_writable()
        if not observation_ids:
            raise ValueError("source observation IDs required")
        rows = [engine.read(key) for key in observation_ids]
        if any(row["kind"] != "observation" for row in rows):
            raise ValueError("evidence sources must be captured observations")
        value = asdict(value) if is_dataclass(value) else value
        value = json.loads(json.dumps(value, allow_nan=False))
        source_epochs = sorted({row["epoch"] for row in rows})
        key = f"m{len(engine._records):05d}"
        engine._records[key] = dict(
            kind="measurement",
            label=str(label),
            value=value,
            epoch=source_epochs[-1],
            source_epochs=source_epochs,
            # An unexecuted, cross-time report has no unambiguous current-state
            # timestamp. Keep it as evidence without allowing object refresh.
            state_epoch=source_epochs[0] if len(source_epochs) == 1 else None,
            observations=list(observation_ids),
            origin="agent_submitted",
            program=None,
        )
        engine._event("add_evidence", {"id": key})
        return key

    def update_object(self, object_id, evidence_id, description):
        """Refresh an object identity hypothesis from current stored evidence."""
        return self._engine.bind_object(object_id, evidence_id, description)

    def object(self, object_id):
        """Read object state and its measured value, without running perception."""
        return self._engine.object(object_id)

    def read(self, evidence_id):
        """Read complete stored evidence; no new measurement."""
        return self._engine.read(evidence_id)

    def operation(self, operation_id):
        """Read an archived operation and its evidence chain."""
        return self._engine.operation(operation_id)

    def derived(self, calculation_id):
        """Read a stored calculation, rejecting stale results."""
        return self._engine.derived(calculation_id)

    def status(self):
        """Automatically returned each tool turn; full records remain available via read."""
        state = self._engine.status()
        # Surface useful numeric estimates, not the full image/track history.
        fields = (
            "found",
            "valid",
            "center_xyz",
            "height_m",
            "length_m",
            "width_m",
            "views",
            "note",
            "camera",
            "reason",
            "usable_fraction",
        )
        for ref in state["objects"].values():
            value = self._engine.read(ref["measurement"])["value"]
            ref["measurement_summary"] = (
                {key: copy.deepcopy(value[key]) for key in fields if key in value}
                if isinstance(value, dict)
                else {}
            )
        operation_id = state["latest_operation"]
        operation = self._engine.operation(operation_id) if operation_id else {}
        state["latest_operation_summary"] = {
            key: copy.deepcopy(operation[key])
            for key in ("id", "label", "execution", "blocked_by", "error", "verification_error")
            if key in operation
        } or None
        diagnostic = next(
            (
                (key, row)
                for key, row in reversed(self._engine._records.items())
                if row["kind"] == "diagnostic"
            ),
            None,
        )
        state["latest_diagnostic"] = None
        if diagnostic is not None:
            key, row = diagnostic
            summary = {
                field: copy.deepcopy(row[field])
                for field in (
                    "label",
                    "status",
                    "selected_branch",
                    "next_action",
                    "reason",
                    "error",
                    "measurement",
                    "operation",
                    "epoch",
                    "measured_interval",
                    "uncertainty_source",
                    "uncertainty_calibrated",
                )
                if field in row
            }
            summary.update(id=key, fresh=row["epoch"] == state["epoch"], unit=row["plan"]["unit"])
            if not summary["fresh"]:
                summary["historical_status"] = summary["status"]
                summary.update(status="stale", next_action=None)
            state["latest_diagnostic"] = summary
        contracts = [(key, row) for key, row in self._engine._records.items()
                     if row.get("kind") == "decision_contract"]
        if contracts:
            key, row = contracts[-1]
            state["latest_decision_contract"] = {
                "id": key,
                **{field: copy.deepcopy(row.get(field)) for field in
                   ("status", "reason", "selected_branch", "assessments", "execution", "end_epoch")},
                "historical_execution_record": True,
            }
        blocks = [(key, row) for key, row in self._engine._records.items()
                  if row.get("kind") == "effect_block"]
        if blocks:
            key, row = blocks[-1]
            state["latest_effect_block"] = {
                "id": key,
                **{field: copy.deepcopy(row.get(field)) for field in
                   ("status", "selected_branch", "execution", "outcome", "reason",
                    "revision_required", "blocked_by", "consumer_outcomes", "probe_operation", "continuation_operation", "end_epoch")},
                "historical_execution_record": True,
            }
        return state
