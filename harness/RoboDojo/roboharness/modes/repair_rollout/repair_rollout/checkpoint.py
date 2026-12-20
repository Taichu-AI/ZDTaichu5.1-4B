"""Private checkpoint admission, before allocating another simulator."""

import hashlib
import inspect
from pathlib import Path


def require_endpoint_restore(restore):
    if "endpoint_restore" not in inspect.signature(restore).parameters:
        raise ValueError(
            "private scene snapshots require a frozen runtime with replay.restore(endpoint_restore=...); select a compatible runtime before boot"
        )


def restart_unavailable(checkpoint, journal):
    if not checkpoint.get("replay_available"):
        return checkpoint.get("replay_reason") or "native prefix is incomplete"
    if not checkpoint.get("namespace_available"):
        return checkpoint.get("namespace_error") or "Python namespace is unavailable"
    count = checkpoint.get("replay_count")
    if type(count) is not int or count < 0 or count > len(journal["actions"]):
        return "checkpoint exceeds the acknowledged native prefix"
    if checkpoint.get("native_step") != count:
        return "checkpoint observation does not match acknowledged native prefix"
    if (
        journal.get("replay_limit_config") == "native"
        and count >= journal["max_replay_steps"]
    ):
        return "native action budget exhausted at restart boundary"
    return None


def verified_snapshot(checkpoint):
    snapshot = checkpoint.get("private_scene_snapshot", {})
    if not snapshot.get("available"):
        return None
    path = Path(snapshot["path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != snapshot["sha256"]:
        raise ValueError("private scene checkpoint hash mismatch")
    return path


def approximate_identity_budget(parent, child_cell, child_boot, child_status):
    """Recorded identity/budget, never a closed parent's mutable status view."""
    import json

    journal = parent.native._physical_replay
    limit = journal.get("max_replay_steps")
    if (
        journal.get("replay_limit_config") != "native"
        or type(limit) is not int
        or limit <= 0
        or child_status.get("step_limit") != limit
    ):
        raise ValueError("native budget differs from frozen ACK journal")
    cell = getattr(parent, "cell", None)
    card = getattr(parent, "card", None)
    expected = dict(
        suite=getattr(cell, "suite", getattr(card, "suite", None)),
        task=getattr(cell, "task", getattr(card, "task", None)),
        layout=getattr(cell, "seed", getattr(card, "seed", None)),
    )
    boot = getattr(parent, "boot_options", {})
    seed = boot.get("eval_seed")
    if seed is None:
        source = getattr(parent, "source", None)
        if source is None:
            source = Path(parent.native.state.root).parents[1]
        manifest = json.loads((Path(source).parent / "manifest.json").read_bytes())
        seed = manifest.get("eval_seed")
        if expected["task"] is None:
            expected["task"] = manifest.get("task")
        if expected["layout"] is None:
            expected["layout"] = manifest.get("layout")
    actual = dict(suite=child_cell.suite, task=child_cell.task, layout=child_cell.seed)
    if (
        expected != actual
        or type(seed) is not int
        or child_boot.get("eval_seed") != seed
    ):
        raise ValueError("recorded task/layout/seed identity differs")
    if card is not None and card.max_env_steps != limit:
        raise ValueError("source TaskCard budget differs from frozen ACK journal")
    return dict(
        identity=expected,
        eval_seed=seed,
        native_step_limit=limit,
        authority="frozen acknowledged native journal and source identity; never closed parent status",
    )
