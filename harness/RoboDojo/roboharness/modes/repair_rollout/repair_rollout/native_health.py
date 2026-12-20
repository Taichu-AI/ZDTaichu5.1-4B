"""Private admission check for known invalid simulator rigid-body hierarchies."""

import hashlib
from pathlib import Path

from .infrastructure import InfrastructureError


def audit_native_log(path):
    path = Path(path)
    if not path.is_file():
        raise InfrastructureError("native physics audit log is unavailable")
    payload = path.read_bytes()
    findings = []
    for number, line in enumerate(
        payload.decode("utf-8", errors="replace").splitlines(), 1
    ):
        text = line.lower()
        if "[error]" in text and (
            "missing xformstack reset" in text
            or ("rigidbodyapi" in text and "unpredicted results" in text)
        ):
            findings.append(dict(line=number, message=line))
    return dict(
        path=str(path),
        sha256=hashlib.sha256(payload).hexdigest(),
        passed=not findings,
        findings=findings,
        limitation="Detects known invalid hierarchy errors; not proof of all simulator physics correctness.",
    )
