"""Fail closed on deployment failures; do not confuse bad robot commands with them.

Historical artifacts are read only. A quarantine report is a sidecar, never a
rewrite of original native scores. Text in model reasoning is not evidence.
"""

import ast
import json
from pathlib import Path
import xml.etree.ElementTree as ET


class InfrastructureError(RuntimeError):
    pass


def preflight_config(cfg):
    """Read-only static validation, before simulator/model work. No service claim."""
    checked = []

    def require(path, label, directory=False):
        path = Path(path).expanduser()
        if not (path.is_dir() if directory else path.is_file()):
            raise InfrastructureError(f"preflight missing {label}: {path}")
        checked.append(str(path))
        return path

    assets = require(cfg["assets"], "assets", True)
    for key in ("python", "sam3_checkpoint"):
        require(cfg[key], key)
    for key in ("native_source", "xpolicylab_root", "xpl_site", "system_libs"):
        require(cfg[key], key, True)
    curobo = require(
        cfg.get("curobo_config", assets / "Robots/x5/curobo.yml"),
        "cuRobo configuration",
    )
    import yaml

    try:
        content = yaml.safe_load(curobo.read_text())
        if not isinstance(content["robot_cfg"]["kinematics"], dict):
            raise ValueError("kinematics must be a mapping")
        urdf = require(curobo.parent / "X5A.urdf", "cuRobo URDF")
        tree = ET.parse(urdf)
        for i in range(1, 7):
            if tree.find(f"./joint[@name='joint{i}']/limit") is None:
                raise ValueError(f"URDF lacks joint{i} limits")
        for mesh in tree.findall(".//mesh"):
            filename = mesh.get("filename")
            if filename:
                require(urdf.parent / filename, "URDF mesh")
        for key in ("da3_config", "perception_config"):
            if cfg.get(key):
                config = require(cfg[key], key)
                tool = json.loads(config.read_text())
                for field in ("python", "checkpoint"):
                    if tool.get(field):
                        require(tool[field], key + " " + field)
                if tool.get("source"):
                    require(tool["source"], key + " source", True)
                if tool.get("model_config"):
                    require(tool["model_config"], key + " model configuration")
                for dependency in tool.get("dependency_paths", []):
                    require(dependency, key + " dependency", True)
    except InfrastructureError:
        raise
    except Exception as exc:
        raise InfrastructureError(
            f"preflight invalid tool configuration: {type(exc).__name__}"
        ) from exc
    return dict(
        passed=True,
        kind="static_dependency_validation",
        service_health_verified=False,
        curobo_config=str(curobo.resolve()),
        checked_files_and_directories=checked,
    )


# These identify deployment/backend faults, not arbitrary model-authored file reads.
_BACKEND_ERRORS = (
    "FileNotFoundError",
    "ModuleNotFoundError",
    "ImportError",
    "ConnectionError",
    "ConnectionRefusedError",
    "ReadTimeout",
    "ConnectTimeout",
    "CUDA out of memory",
    "CUDA error",
    "No such file or directory",
    "ServiceUnavailable",
    "service unavailable",
    "connection refused",
    "HTTP 503",
    "HTTP 502",
    "PermissionError",
    "Input/output error",
)


def _unavailable(value):
    if isinstance(value, dict):
        if value.get("status") == "unavailable":
            error = str(value.get("error", value.get("reason", "")))
            if value.get("backend") == "curobo-v2" or any(
                marker.lower() in error.lower() for marker in _BACKEND_ERRORS
            ):
                yield error
        for child in value.values():
            yield from _unavailable(child)
    elif isinstance(value, list):
        for child in value:
            yield from _unavailable(child)


def tool_infrastructure_errors(result):
    """Only runtime receipts: structured unavailable + backend failure evidence."""
    found = list(_unavailable(result))
    exception = str(result.get("exception") or "") if isinstance(result, dict) else ""
    # Transport/GPU faults are not bad task decisions. Generic missing files
    # remain unclassified unless a backend explicitly reports unavailable.
    if any(
        marker.lower() in exception.lower()
        for marker in (
            "ConnectionRefusedError",
            "ConnectTimeout",
            "ReadTimeout",
            "CUDA out of memory",
            "CUDA error",
            "Input/output error",
        )
    ):
        found.append(exception)
    stdout = result.get("stdout", "") if isinstance(result, dict) else ""
    for line in stdout.splitlines():
        # print(label, receipt) is common; parse the actual dict, never code/reasoning.
        start = line.find("{")
        if start < 0:
            continue
        value = None
        for parser in (json.loads, ast.literal_eval):
            try:
                value = parser(line[start:])
                break
            except (ValueError, SyntaxError, TypeError):
                pass
        if value is not None:
            found.extend(_unavailable(value))
    return list(dict.fromkeys(found))


def trajectory_infrastructure(trajectory):
    findings = []
    result = trajectory.get("result") or {}
    if result.get("infrastructure_error"):
        findings.append(
            dict(step=None, reason=result["infrastructure_error"], source="termination")
        )
    for step in trajectory.get("steps", []):
        for error in tool_infrastructure_errors(step.get("result") or {}):
            findings.append(
                dict(step=step.get("index"), reason=error, source="tool_receipt")
            )
    return findings


def quarantine_report(trajectory):
    findings = trajectory_infrastructure(trajectory)
    return dict(
        schema="repair-rollout-infrastructure-audit-v1",
        eligible_for_failure_learning=not bool(findings),
        classification="infrastructure_affected"
        if findings
        else "no_detected_infrastructure_fault",
        findings=findings,
        scope="recorded tool receipts and termination; not proof of complete health",
    )


def receipt_infrastructure(result):
    return [
        dict(reason=error, source="tool_receipt")
        for error in tool_infrastructure_errors(result)
    ]
