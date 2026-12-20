"""Small native-trajectory diagnostics; no simulator, artifact reads or loss changes."""

from collections import defaultdict
from urllib.parse import quote

import numpy as np


def task_key(config):
    cell = config.get("cell") or {}
    if "suite" not in cell or "task" not in cell:
        return None
    return "/".join(
        quote(str(x), safe="")
        for x in (config.get("robot", "libero"), cell["suite"], cell["task"])
    )


def trajectory_progress(rows, episode, *, task=None):
    calls = [c for q in rows for c in q.get("calls", [])]
    results = [c.get("result") or {} for c in calls]
    errors = sum(bool(r.get("exception") or r.get("error")) for r in results)
    tail = results[-10:]
    # Python receipts report steps consumed by this call, not a cumulative counter.
    tail_steps = (
        sum(r["env_steps"] for r in tail)
        if tail and all(isinstance(r.get("env_steps"), (int, float)) for r in tail)
        else None
    )
    return dict(
        task=task,
        requests=len(rows),
        tool_calls=len(calls),
        tool_errors=errors,
        env_steps=episode.get("env_steps"),
        wall_s=episode.get("wall_s"),
        tail_env_steps=tail_steps,
    )


def task_success_metrics(tasks, successes, *, prefix):
    """Aggregate native episode-weighted and task-equal rates for one cohort."""
    grouped = defaultdict(list)
    for task, success in zip(tasks, successes, strict=True):
        if task is not None:
            grouped[task].append(bool(success))
    if not grouped:
        return {}
    metrics = {
        f"{prefix}/episodes": sum(len(v) for v in grouped.values()),
        f"{prefix}/tasks_observed": len(grouped),
        f"{prefix}/tasks_without_success": sum(not any(v) for v in grouped.values()),
        f"{prefix}/tasks_succeeded": sum(any(v) for v in grouped.values()),
        f"{prefix}/task_macro_success_rate": float(
            np.mean([np.mean(v) for v in grouped.values()])
        ),
        f"{prefix}/success_rate": float(
            np.mean([x for v in grouped.values() for x in v])
        ),
    }
    return metrics


def fresh_progress_metrics(progress, successes, outcomes):
    """Batch diagnostics from fresh carriers, including those replaced by replay."""
    metrics = task_success_metrics(
        [p.get("task") for p in progress], successes, prefix="progress/batch"
    )
    for success, name in ((True, "success"), (False, "failure")):
        cohort = [
            p for p, s in zip(progress, successes, strict=True) if bool(s) == success
        ]
        metrics[f"progress/{name}/episodes"] = len(cohort)
        if not cohort:
            continue
        for field in ("requests", "env_steps", "wall_s"):
            values = [p[field] for p in cohort if p.get(field) is not None]
            if values:
                for label, value in (
                    ("mean", np.mean(values)),
                    ("median", np.median(values)),
                    ("p90", np.percentile(values, 90)),
                ):
                    metrics[f"progress/{name}/{field}/{label}"] = float(value)
        metrics[f"progress/{name}/tool_error_rate"] = sum(
            p["tool_errors"] for p in cohort
        ) / max(1, sum(p["tool_calls"] for p in cohort))
        metrics[f"progress/{name}/episodes_with_tool_error_rate"] = float(
            np.mean([p["tool_errors"] > 0 for p in cohort])
        )
    failed = [p for p, s in zip(progress, successes, strict=True) if not s]
    budget = [
        p
        for p, s, o in zip(progress, successes, outcomes, strict=True)
        if not s and o == "budget_failure"
    ]
    for cohort, name in ((failed, "failure"), (budget, "budget_failure")):
        for field, label in (
            ("env_steps", "zero_env_steps_rate"),
            ("tail_env_steps", "tail10_zero_env_steps_rate"),
        ):
            values = [p[field] for p in cohort if p.get(field) is not None]
            metrics[f"progress/{name}/{label}_observations"] = len(values)
            if values:
                metrics[f"progress/{name}/{label}"] = float(
                    np.mean([v == 0 for v in values])
                )
    return metrics
