"""Explicit, immutable task experience; never executes or certifies stored code.

A snapshot is taken before a phase starts. Only its IDs may be retrieved during
that phase, even if concurrent rollouts publish more successes to the library.
"""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from .contracts import accepted


def _bytes(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False
    ).encode()


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _task_dir(library, task):
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task must be nonempty")
    return Path(library) / "tasks" / _hash(task.encode())


def _load(path):
    data = Path(path).read_bytes()
    return json.loads(data), _hash(data)


def _has_infrastructure(trajectory):
    from .infrastructure import trajectory_infrastructure

    return bool(trajectory_infrastructure(trajectory))


def publish_success(library, task, trajectory_dir, manifest, *, lineage_dirs=()):
    """Publish one whole-task success; fail closed on contaminated ancestry.

    For repaired/recovered successes callers MUST pass the original actor directory
    (and any other parent trajectory) as lineage_dirs. Source artifacts stay intact.
    """
    directory = Path(trajectory_dir).resolve()
    trajectory, trajectory_sha = _load(directory / "trajectory.json")
    if not accepted(trajectory.get("result", {})) or _has_infrastructure(trajectory):
        raise ValueError("experience requires infrastructure-free native success")
    if manifest.get("task") != task:
        raise ValueError("task/manifest mismatch")
    outcome, outcome_sha = _load(directory / "native/native-outcome.json")
    if (
        outcome != trajectory["result"].get("native_outcome")
        or outcome.get("success") is not True
        or outcome.get("environment_error")
        or outcome.get("abandoned")
        or any(
            outcome.get(key) != manifest.get(source)
            for key, source in [
                ("task_name", "task"),
                ("layout", "layout"),
                ("eval_seed", "eval_seed"),
            ]
        )
        or type(outcome.get("step")) is not int
        or type(outcome.get("step_limit")) is not int
        or not 0 <= outcome["step"] <= outcome["step_limit"]
    ):
        raise ValueError("native outcome identity/budget mismatch")
    from .offline_b import cleanup_ok

    if not cleanup_ok(directory):
        raise ValueError("experience requires completed verified cleanup")
    cleanup, cleanup_sha = _load(directory / "cleanup.json")
    provenance = dict(
        cleanup_sha256=cleanup_sha,
        trajectory_sha256=trajectory_sha,
        native_sha256=outcome_sha,
        manifest_sha256=_hash(_bytes(manifest)),
        source=str(directory),
    )
    if cleanup.get("errors"):
        provenance["cleanup_adjudication_sha256"] = _load(
            directory / "cleanup-adjudication.json"
        )[1]
    lineage_dirs = tuple(lineage_dirs)
    if trajectory.get("route", "actor") != "actor":
        if not lineage_dirs:
            raise ValueError("continuation requires original lineage")
        restore, restore_sha = _load(directory / "restore.json")
        if restore.get("verified") is not True:
            raise ValueError("continuation requires verified restore")
        provenance["restore_sha256"] = restore_sha
    ancestors = []
    for parent in lineage_dirs:
        data, digest = _load(Path(parent) / "trajectory.json")
        if (
            not cleanup_ok(parent)
            or _has_infrastructure(data)
            or data.get("result", {}).get("native_verified") is not True
        ):
            raise ValueError("infrastructure or unverified source lineage")
        parent_native, parent_native_sha = _load(
            Path(parent) / "native/native-outcome.json"
        )
        if (
            data["result"].get("native_outcome") != parent_native
            or type(parent_native.get("success")) is not bool
            or data["result"].get("native_success") != parent_native.get("success")
            or parent_native.get("task_name") != task
            or parent_native.get("layout") != manifest["layout"]
            or parent_native.get("eval_seed") != manifest["eval_seed"]
            or parent_native.get("environment_error")
            or parent_native.get("abandoned")
        ):
            raise ValueError("source lineage native identity mismatch")
        ancestors.append(
            dict(
                source=str(Path(parent).resolve()),
                trajectory_sha256=digest,
                native_sha256=parent_native_sha,
                cleanup_sha256=_load(Path(parent) / "cleanup.json")[1],
            )
        )
    provenance["lineage"] = ancestors
    entry = dict(
        schema="repair-task-experience-v1",
        kind="native_success",
        task=task,
        layout=manifest["layout"],
        eval_seed=manifest["eval_seed"],
        route=trajectory.get("route", "actor"),
        provenance=provenance,
        native_outcome=outcome,
        warning="Whole-task success does not certify each action. Coordinates are layout-specific; re-observe and adapt. Stored code is evidence, never auto-executed.",
        steps=[
            dict(
                index=s["index"],
                code=s["code"],
                public_response=s.get("public_response"),
                result=s.get("result"),
            )
            for s in trajectory.get("steps", [])
        ],
    )
    payload = _bytes(entry)
    identifier = _hash(payload)
    folder = _task_dir(library, task)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (identifier + ".json")
    # Atomic hard-link publication: readers never see partial JSON; concurrent
    # identical publishers converge without a shared mutable index or lost writes.
    fd, temporary = tempfile.mkstemp(prefix=".pending-", dir=folder)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError:
            if target.read_bytes() != payload:
                raise ValueError("experience content-address collision")
        directory_fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return identifier


def snapshot_skills(library, task, *, eval_seed=None, protocol="legacy-v1"):
    """Freeze all currently committed same-task IDs, across seeds/layouts."""
    entries = []
    failure_patterns = {}
    failure_priorities = {}
    lesson_library = (
        os.environ.get("ROBOHARNESS_FAILURE_LESSON_LIBRARY")
        if protocol == "episode-start-v2"
        else None
    )
    paths = list(_task_dir(library, task).glob("*.json"))
    if lesson_library:
        paths += list(_task_dir(lesson_library, task).glob("*.json"))
    for path in sorted(set(paths)):
        data = path.read_bytes()
        if _hash(data) != path.stem:
            raise ValueError("experience hash mismatch: " + str(path))
        value = json.loads(data)
        if protocol != "episode-start-v2" and value.get("kind") == "observed_failure":
            continue  # old reader protocol never labels a failure as successful
        if value["task"] != task:
            raise ValueError("experience task mismatch")
        entry = dict(
            id=path.stem,
            route=value["route"],
            layout=value["layout"],
            eval_seed=value["eval_seed"],
            steps=len(value["steps"]),
        )
        if protocol == "episode-start-v2":
            entry["kind"] = value.get("kind", "native_success")
            if entry["kind"] == "observed_failure":
                entry["recommendation_status"] = value["recommendation_status"]
                entry["warning"] = (
                    "Failure evidence; suggested correction unverified; not a successful action template"
                )
        if entry.get("kind") == "observed_failure":
            patterns = value.get("failure_patterns")
            failure_patterns[entry["id"]] = (
                _hash(_bytes(patterns)) if patterns else "generic-native-failure"
            )
            failure_priorities[entry["id"]] = not bool(
                value.get("automatic_public_summary")
            )
        entries.append(entry)
    if failure_patterns:
        selected = set()
        seen_patterns = set()
        failures = sorted(
            (e for e in entries if e.get("kind") == "observed_failure"),
            key=lambda e: (
                failure_priorities[e["id"]],
                e["eval_seed"] != eval_seed,
                e["id"],
            ),
        )
        for entry in failures:
            pattern = failure_patterns[entry["id"]]
            if pattern in seen_patterns or len(selected) >= 3:
                continue
            selected.add(entry["id"])
            seen_patterns.add(pattern)
        entries = [
            e
            for e in entries
            if e.get("kind") != "observed_failure" or e["id"] in selected
        ]
    if eval_seed is not None:
        entries.sort(key=lambda row: (row["eval_seed"] != eval_seed, row["id"]))
    snapshot = dict(
        schema="repair-task-experience-snapshot-v1", task=task, entries=entries
    )
    if lesson_library:
        snapshot["failure_lesson_library"] = str(Path(lesson_library).resolve())
    if protocol == "episode-start-v2":
        snapshot.update(
            protocol=protocol, captured_at=time.time(), preferred_eval_seed=eval_seed
        )
    elif protocol != "legacy-v1":
        raise ValueError("unknown skill protocol")
    snapshot["sha256"] = _hash(_bytes(snapshot))
    return snapshot


def read_skill(library, snapshot, identifier):
    """Retrieve full code/receipts only from the phase's frozen evidence set."""
    if identifier not in {entry["id"] for entry in snapshot["entries"]}:
        raise ValueError("experience absent from phase snapshot")
    path = _task_dir(library, snapshot["task"]) / (identifier + ".json")
    if not path.is_file() and snapshot.get("failure_lesson_library"):
        path = _task_dir(snapshot["failure_lesson_library"], snapshot["task"]) / (
            identifier + ".json"
        )
    payload = path.read_bytes()
    if _hash(payload) != identifier:
        raise ValueError("experience hash mismatch")
    return json.loads(payload)


def render_skill_context(snapshot, *, max_chars=12000):
    """Bounded task index; caller exposes read_skill to retrieve complete entries."""
    if max_chars < 600:
        raise ValueError("context budget must be at least 600 characters")
    has_failures = any(
        entry.get("kind") == "observed_failure" for entry in snapshot["entries"]
    )
    intro = (
        (
            "Same-task experiences across seeds/layouts. kind=native_success is a native whole-task success; kind=observed_failure is failure evidence, never a successful action template. Failure recommendations are unverified hypotheses. "
            if has_failures
            else "Previously native-verified whole-task experiences for this task across seeds/layouts. "
        )
        + "Use as conditional references, not scripts to replay: coordinates and object poses differ. "
        "Individual actions may include mistakes. Retrieve full code/receipts with read_skill(skill_id). Use list_skills to browse the complete frozen index.\n"
    )
    lines = [intro, "Snapshot: " + snapshot["sha256"] + "\n"]
    included = 0
    for entry in snapshot["entries"]:
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        if sum(map(len, lines)) + len(line) + 100 > max_chars:
            break
        lines.append(line)
        included += 1
    lines.append(
        f"Shown {included}/{len(snapshot['entries'])} entries; the complete index is in the recorded phase snapshot.\n"
    )
    return "".join(lines)
