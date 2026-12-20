"""Serializable contracts; no simulator or model dependency."""

from dataclasses import dataclass, asdict
from pathlib import Path
import json
import math
import hashlib
import os
import tempfile


_last_json_writes = {}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode()
    key = str(path.absolute())
    checksum = hashlib.sha256(raw).digest()
    previous = _last_json_writes.get(key)
    if previous is not None and checksum == previous[0]:
        try:
            stat = path.stat()
            if (stat.st_ino, stat.st_size, stat.st_mtime_ns) == previous[1]:
                return  # unchanged owner write; no shared open/write/rename/close
        except FileNotFoundError:
            pass
    fd, temp = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            stat = os.fstat(stream.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)
    if len(_last_json_writes) >= 128:
        _last_json_writes.pop(next(iter(_last_json_writes)))
    _last_json_writes[key] = (checksum, (stat.st_ino, stat.st_size, stat.st_mtime_ns))


@dataclass(frozen=True)
class Budget:
    actor_calls: int = 100
    judge_calls: int = 10
    debugger_calls: int = 40
    attempts_per_path: int = 2
    total_model_calls: int = 270
    phase_seconds: float = 0  # 0 disables the phase wall-clock deadline

    def __post_init__(self):
        for key, value in asdict(self).items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
                or (value == 0 and key != "phase_seconds")
            ):
                raise ValueError(
                    "finite positive budget required (phase_seconds also accepts 0): "
                    + key
                )
            if key != "phase_seconds" and not isinstance(value, int):
                raise ValueError("integer budget required: " + key)


def validate_diagnosis(value, trajectory):
    """Validate evidence shape and cell boundaries, not causal truth itself."""
    if not isinstance(value, dict):
        raise ValueError("diagnosis must be an object")
    count = len(trajectory["steps"])
    canonical = "repair_before_step" in value or "recovery_after_step" in value
    keys = (
        ("repair_before_step", "recovery_after_step")
        if canonical
        else ("error_step", "recover_after_step")
    )
    for key in keys:
        n = value.get(key)
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= count:
            raise ValueError(key + " must identify a recorded step (1-based)")
    repair, recovery = (value[key] for key in keys)
    if canonical:
        # The two purposes need separately justified states, not one shared cell.
        for field in (
            "repair_reason",
            "repair_state",
            "recovery_reason",
            "recovery_state",
        ):
            if not isinstance(value.get(field), str) or not value[field].strip():
                raise ValueError("nonempty diagnosis field required: " + field)
        for alias, expected in (
            ("error_step", repair),
            ("recover_after_step", recovery),
        ):
            if alias in value and value[alias] != expected:
                raise ValueError("conflicting legacy diagnosis field: " + alias)
    elif recovery != repair:
        # Read legacy diagnoses under their original same-cell contract.
        raise ValueError(
            "legacy recovery must restart immediately after the causal error_step"
        )
    for key in (
        "cause",
        "evidence",
        "repair_goal",
        "verification",
        "recovery_plan",
        "final_failure",
        "causal_chain",
        "later_correction_check",
        "counterevidence",
    ):
        if not isinstance(value.get(key), str) or not value[key].strip():
            raise ValueError("nonempty diagnosis field required: " + key)
    refs = value.get("evidence_steps")
    if (
        not isinstance(refs, list)
        or not refs
        or any(type(n) is not int or not 1 <= n <= count for n in refs)
    ):
        raise ValueError("evidence_steps must refer to recorded steps")
    if repair not in refs or recovery not in refs:
        raise ValueError(
            "evidence_steps must include the causal repair and recovery boundary steps"
        )
    if value.get("confidence") not in ("high", "medium"):
        raise ValueError("weak causal evidence requires inconclusive, not a diagnosis")
    if value.get("recoverable") not in ("yes", "uncertain", "no"):
        raise ValueError("recoverable must be yes/uncertain/no; it is a hypothesis")
    return dict(
        value,
        status="unverified_diagnosis",
        repair_before_step=repair,
        recovery_after_step=recovery,
        error_step=repair,
        recover_after_step=recovery,
        rollback_after_step=repair - 1,
    )


def branch_start(diagnosis, route):
    if route == "repair":
        return (
            diagnosis["repair_before_step"]
            if "repair_before_step" in diagnosis
            else diagnosis["error_step"]
        ) - 1
    if route == "recovery":
        return (
            diagnosis["recovery_after_step"]
            if "recovery_after_step" in diagnosis
            else diagnosis["recover_after_step"]
        )
    raise ValueError("unknown route")


def accepted(result):
    return (
        result.get("native_success") is True
        and result.get("native_verified") is True
        and result.get("restore_verified") is True
        and not result.get("infrastructure_error")
    )
