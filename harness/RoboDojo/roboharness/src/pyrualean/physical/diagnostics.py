"""Predeclared numeric branch tests; no success oracle or automatic recovery action."""

import copy
import dis
import hashlib
import inspect
import math


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _plan(measurement, branches, unit):
    if not callable(measurement) or not isinstance(unit, str) or not unit.strip():
        raise ValueError("diagnose requires a callable measurement and explicit unit")
    if not isinstance(branches, list) or len(branches) < 2:
        raise ValueError("diagnose requires at least two branches")
    clean = []
    for branch in branches:
        if not isinstance(branch, dict):
            raise ValueError("each branch must be a dict")
        name, next_action = branch.get("name"), branch.get("next_action")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("each branch needs a name")
        if not isinstance(next_action, str) or not next_action.strip():
            raise ValueError("each branch needs a next_action description")
        interval = branch.get("interval")
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            raise ValueError("branch interval must contain lower and upper bounds")
        low = _number(interval[0], "lower bound")
        high = _number(interval[1], "upper bound")
        if low > high:
            raise ValueError("branch lower bound exceeds upper bound")
        clean.append(dict(name=name.strip(), next_action=next_action.strip(), interval=[low, high]))
    if len({branch["name"] for branch in clean}) != len(clean):
        raise ValueError("branch names must be unique")
    if len({branch["next_action"] for branch in clean}) < 2:
        raise ValueError("branches must describe different next actions")
    try:
        source = inspect.getsource(measurement)
    except (TypeError, OSError):
        source = dis.Bytecode(measurement).dis()
    return dict(
        branches=clean,
        unit=unit.strip(),
        measurement_program=source,
        measurement_sha256=hashlib.sha256(source.encode()).hexdigest(),
        uncertainty_calibrated=False,
        assumptions_origin="agent_declared",
    )


def _assess(value, plan):
    if not isinstance(value, dict) or type(value.get("valid")) is not bool:
        raise ValueError("measurement must return a dict with boolean valid")
    unknown = dict(status="unknown", selected_branch=None, next_action=None)
    if not value["valid"]:
        return {**unknown, "reason": "measurement invalid or unavailable"}
    measured = _number(value.get("value"), "measurement value")
    uncertainty = _number(value.get("uncertainty"), "measurement uncertainty")
    if uncertainty < 0:
        raise ValueError("measurement uncertainty must be nonnegative")
    source = value.get("uncertainty_source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("measurement must declare uncertainty_source")
    low = _number(measured - uncertainty, "measurement interval lower bound")
    high = _number(measured + uncertainty, "measurement interval upper bound")
    intersected = [
        branch
        for branch in plan["branches"]
        if low <= branch["interval"][1] and high >= branch["interval"][0]
    ]
    result = dict(
        **unknown,
        value=measured,
        uncertainty=uncertainty,
        uncertainty_source=source,
        uncertainty_calibrated=False,
        measured_interval=[low, high],
        intersected_branches=[branch["name"] for branch in intersected],
        reason="measurement interval is outside or crosses declared branch domains",
    )
    if len(intersected) == 1:
        branch = intersected[0]
        if branch["interval"][0] <= low and high <= branch["interval"][1]:
            result.update(
                status="selected",
                selected_branch=branch["name"],
                next_action=branch["next_action"],
                reason="entire declared measurement interval fits exactly one branch domain",
            )
    return result


def diagnose(
    workspace, label, measurement, branches, *, unit, action=None, parameters=None, affects=None
):
    """Capture before/after, optionally act, then run a read-only scalar test.

    measurement(rows) receives the two captured RGB/state rows. It returns valid,
    value, uncertainty and uncertainty_source. Ranges and uncertainty are supplied
    by the agent, not calibrated guarantees. Never execute a selected next action.
    """
    workspace._assert_writable()
    if workspace._active_operation is not None:
        raise RuntimeError("nested diagnostic operations are not supported")
    plan = _plan(measurement, branches, unit)
    operation_id = f"op{len(workspace._operations):05d}"
    record = dict(
        kind="diagnostic",
        label=str(label),
        plan=plan,
        operation=operation_id,
        status="pending",
        selected_branch=None,
        next_action=None,
        measurement=None,
    )
    try:
        operation = workspace.execute(
            label,
            action=action,
            parameters=parameters,
            affects=affects,
            _diagnostic_plan=plan,
        )
        observations = [operation["before_observation"], operation["after_observation"]]
        evidence_id = workspace.measure(f"{label}:diagnostic", measurement, observations)
        record["measurement"] = evidence_id
        record.update(_assess(workspace.read(evidence_id)["value"], plan))
    except BaseException as exc:
        record.update(status="error", error=f"{type(exc).__name__}: {exc}")
        operation = workspace._operations.get(operation_id)
        if operation is not None and operation["execution"] == "completed":
            operation["verification_error"] = record["error"]
        raise
    finally:
        # Argument validation before execute creates no operation. Once an
        # operation exists, preserve partial motion and failed verification too.
        if operation_id in workspace._operations:
            record["epoch"] = workspace._epoch
            diagnostic_id = f"d{len(workspace._records):05d}"
            workspace._records[diagnostic_id] = copy.deepcopy(record)
            workspace._operations[operation_id]["diagnostic_record"] = diagnostic_id
            workspace._event("diagnostic", {"id": diagnostic_id, "operation": operation_id})
    return dict(id=diagnostic_id, **copy.deepcopy(record))
