"""PPO dashboard metrics adapted to trajectory rewards and request-sampled PPO."""

import numbers

import numpy as np
import torch

from verl import DataProto
from verl.experimental.fully_async_policy.robot_progress import (
    fresh_progress_metrics,
    trajectory_progress,
)
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
)
from verl.trainer.ppo.robot_policy import trajectory_reward


def _stats(name, values):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return {}
    return {
        f"{name}/{key}": float(fn(values))
        for key, fn in dict(mean=np.mean, min=np.min, max=np.max, std=np.std).items()
    }


def collect_metrics(
    batch,
    timing_raw,
    n_gpus,
    *,
    request_cost=0.0,
    request_cost_after=30,
):
    """Use a shallow metric view; never alter loss masks, rewards or training state."""
    rows = batch.non_tensor_batch["robot_requests"]
    terminal = np.asarray(batch.non_tensor_batch["robot_return"], dtype=float)
    fresh_return = np.asarray(
        batch.non_tensor_batch.get("robot_fresh_return", terminal), dtype=float
    )
    fresh_success = np.asarray(
        batch.non_tensor_batch.get("robot_fresh_success", terminal == 1), dtype=bool
    )
    breakdowns = [
        trajectory_reward(
            qs,
            base,
            request_cost=request_cost,
            request_cost_after=request_cost_after,
        )
        for qs, base in zip(rows, terminal, strict=True)
    ]
    format_cost = np.array([r["format"] for r in breakdowns])
    request_penalty = np.array([r["request"] for r in breakdowns])
    immediate = [r["costs"] for r in breakdowns]
    total_cost = np.array([sum(costs) for costs in immediate])
    task_return = terminal + total_cost
    generated = [sum(len(q["token_ids"]) for q in qs) for qs in rows]
    fresh_generated = batch.non_tensor_batch.get(
        "robot_fresh_generated_tokens", generated
    )
    calls = [sum(len(q.get("calls", [])) for q in qs) for qs in rows]
    view = DataProto(
        batch=batch.batch.clone(recurse=False),
        non_tensor_batch=dict(batch.non_tensor_batch),
        meta_info=dict(batch.meta_info),
    )
    # The policy adapter applies these scalar rewards in request GAE, not in the generic PPO
    # token rewards. Report their real trajectory sums through the standard keys.
    for key, values in (
        ("token_level_scores", terminal),
        ("token_level_rewards", task_return),
    ):
        tensor = torch.zeros_like(batch.batch["response_mask"], dtype=torch.float32)
        tensor[:, -1] = torch.as_tensor(
            values, dtype=torch.float32, device=tensor.device
        )
        view.batch[key] = tensor
    view.non_tensor_batch["__num_turns__"] = np.array([len(qs) for qs in rows])
    view.non_tensor_batch["tool_call_counts"] = np.array(calls)
    view.meta_info["global_token_num"] = batch.batch["attention_mask"].sum(-1).tolist()
    metrics = compute_data_metrics(view, use_critic=False)
    for field in ("queue_s", "review_s", "join_wait_s", "early_submitted"):
        key = "robot_value_" + field
        if key in batch.non_tensor_batch:
            metrics.update(_stats("robot/value_" + field, batch.non_tensor_batch[key]))
    # Training stores advantages in `returns` for engine compatibility; those
    # are not value targets. Use observed undiscounted request returns instead.
    returns = []
    for costs, reward in zip(immediate, terminal, strict=True):
        value = float(reward)
        for cost in reversed(costs):
            value += cost
            returns.append(value)
    for name, values in (
        ("reward", task_return),
        ("reward/terminal", terminal),
        ("reward/format_penalty", format_cost),
        ("reward/request_penalty", request_penalty),
        ("reward/code_penalty", np.array([r["code"] for r in breakdowns])),
        ("critic/returns", returns),
        (
            "critic/values",
            [float(v) for vs in batch.non_tensor_batch["robot_values"] for v in vs],
        ),
        ("response_length/generated", generated),
    ):
        metrics.update(_stats(name, values))
    if "robot_value_disabled" in batch.non_tensor_batch:
        metrics["robot/value_critic_disabled_rate"] = float(
            np.mean(batch.non_tensor_batch["robot_value_disabled"])
        )
    # Event-level reviewer diagnostics. `step_like` is the one that matters:
    # a curve that stays flat and jumps only on the final turn concentrates all
    # advantage on one turn and gives no gradient on earlier decisions, so a high
    # rate means the reviewer is copying the outcome instead of explaining it.
    for key, name in (
        ("robot_value_step_like", "robot/value_step_like_rate"),
        ("robot_value_range", "robot/value_range"),
        ("robot_value_milestones", "robot/value_milestones"),
        ("robot_value_events", "robot/value_event_kinds"),
    ):
        if key in batch.non_tensor_batch:
            metrics[name] = float(
                np.mean(np.asarray(batch.non_tensor_batch[key], dtype=float))
            )
    selected = int(batch.batch["response_mask"].sum().item())
    credit = int(
        (batch.batch["response_mask"] * batch.batch["robot_credit"]).sum().item()
    )
    metrics.update(
        {
            "reward/success_rate": float(np.mean(fresh_success)),
            "reward/format_error_rate": sum(
                bool(q.get("format_error")) for qs in rows for q in qs
            )
            / max(1, sum(len(qs) for qs in rows)),
            "training/batch_trajectories": len(rows),
            "training/batch_groups": len(set(batch.non_tensor_batch["uid"])),
            "training/selected_tokens": selected,
            "training/task_credit_tokens": credit,
            "training/task_credit_fraction": credit / max(1, selected),
            "perf/generated_tokens": sum(fresh_generated),
            "perf/episodes_per_second": len(rows) / max(timing_raw["step"], 1e-9),
            "perf/generated_tokens_per_second": sum(fresh_generated)
            / max(timing_raw["step"], 1e-9),
        }
    )
    # Prefer pre-replay snapshots; legacy queued records remain usable. Do not
    # present a replay carrier's behavior as a newly generated episode.
    progress = batch.non_tensor_batch.get(
        "robot_fresh_progress", batch.non_tensor_batch.get("robot_progress")
    )
    if progress is None and not np.any(
        batch.non_tensor_batch.get("robot_replay", False)
    ):
        episodes = batch.non_tensor_batch.get("robot_episode", [{} for _ in rows])
        progress = [
            trajectory_progress(qs, ep) for qs, ep in zip(rows, episodes, strict=True)
        ]
    if progress is not None:
        fresh_outcomes = batch.non_tensor_batch.get(
            "robot_fresh_outcome",
            batch.non_tensor_batch.get("robot_outcome", [None] * len(rows)),
        )
        metrics.update(fresh_progress_metrics(progress, fresh_success, fresh_outcomes))
    replay = np.asarray(
        batch.non_tensor_batch.get("robot_replay", np.zeros(len(rows))), dtype=bool
    )
    token_credit = batch.batch["response_mask"] * batch.batch["robot_credit"]
    replay_credit = float(token_credit[replay].sum().item())
    fresh_credit = float(token_credit[~replay].sum().item())
    fresh_selected = float(batch.batch["response_mask"][~replay].sum().item())
    metrics.update(
        {
            "training/fresh_task_credit_tokens": fresh_credit,
            "training/fresh_task_credit_fraction": fresh_credit / max(1, selected),
            "training/fresh_selected_tokens": fresh_selected,
            "training/fresh_credit_retention_fraction": fresh_credit
            / max(1, fresh_selected),
            "training/task_credit_available": int(credit > 0),
            "replay/task_credit_tokens": replay_credit,
            "replay/task_credit_share": replay_credit / max(1, credit),
        }
    )
    outcomes = np.asarray(
        batch.non_tensor_batch.get(
            "robot_fresh_outcome", batch.non_tensor_batch["robot_outcome"]
        )
    )
    for name in (
        "success",
        "budget_failure",
        "early_stop",
        "code_failure",
        "false_success",
    ):
        metrics[f"reward/outcome/{name}_rate"] = float(np.mean(outcomes == name))
    metrics["reward/false_success_rate"] = float(np.mean(outcomes == "false_success"))
    metrics["reward/budget_failure_rate"] = float(np.mean(outcomes == "budget_failure"))
    metrics["reward/cost_cap_rate"] = float(
        np.mean(
            format_cost - total_cost >= np.where(terminal == 1.0, 0.30, 0.10) - 1e-9
        )
    )
    for success, name in ((True, "success"), (False, "failure")):
        indices = (terminal == 1.0) == success
        if indices.any():
            metrics.update(_stats(f"reward/{name}", task_return[indices]))
    if "difficulty_bucket" in batch.non_tensor_batch:
        buckets = np.asarray(batch.non_tensor_batch["difficulty_bucket"])
        ids = batch.non_tensor_batch["uid"]
        for bucket in ("easy", "middle", "hard_recovery", "hard_unseen", "explore"):
            mask = buckets == bucket
            metrics[f"difficulty/training/{bucket}/groups"] = len(set(ids[mask]))
            metrics[f"difficulty/training/{bucket}/fraction"] = float(mask.mean())
            if mask.any():
                metrics[f"difficulty/training/{bucket}/fresh_success_rate"] = float(
                    fresh_success[mask].mean()
                )
        metrics["difficulty/training/estimated_success_rate"] = float(
            np.mean(batch.non_tensor_batch["difficulty_success_estimate"])
        )
    if "robot_replay" in batch.non_tensor_batch:
        replay = np.asarray(batch.non_tensor_batch["robot_replay"], dtype=bool)
        ids = batch.non_tensor_batch["uid"]
        all_failed = np.asarray(
            batch.non_tensor_batch["robot_replay_all_failed"], dtype=bool
        )
        failed_groups = len(set(ids[all_failed]))
        replaced_groups = len(set(ids[replay]))
        metrics.update(
            {
                "replay/trajectories": int(replay.sum()),
                "replay/fraction": float(replay.mean()),
                "replay/all_failed_groups": failed_groups,
                "replay/replaced_groups": replaced_groups,
                "replay/hit_rate": replaced_groups / max(1, failed_groups),
                "replay/training_success_rate": float(np.mean(terminal == 1)),
                "replay/fresh_return_mean": float(fresh_return.mean()),
                "replay/limited_groups": len(
                    set(
                        ids[
                            np.asarray(
                                batch.non_tensor_batch.get(
                                    "robot_replay_limited", np.zeros(len(rows))
                                ),
                                dtype=bool,
                            )
                        ]
                    )
                ),
            }
        )
    if "robot_source" in batch.non_tensor_batch:
        sources = np.asarray(batch.non_tensor_batch["robot_source"])
        for source in sorted(set(sources)):
            indices = np.flatnonzero(sources == source)
            prefix = f"robot/{source}"
            metrics.update(_stats(f"{prefix}/reward", task_return[indices]))
            metrics.update(
                {
                    f"{prefix}/success_rate": float(np.mean(fresh_success[indices])),
                    f"{prefix}/trajectories": len(indices),
                    f"{prefix}/groups": len(
                        set(batch.non_tensor_batch["uid"][indices])
                    ),
                    f"{prefix}/generated_tokens": sum(generated[i] for i in indices),
                    f"{prefix}/training_tokens": int(
                        batch.batch["response_mask"][indices].sum()
                    ),
                    f"{prefix}/value_fallback_rate": float(
                        np.mean(
                            np.asarray(batch.non_tensor_batch["robot_value_fallback"])[
                                indices
                            ]
                        )
                    ),
                }
            )
            for key in (
                "processing_times",
                "tool_calls_times",
                "robot_value_review_s",
                "robot_value_queue_s",
                "robot_value_join_wait_s",
                "robot_value_early_submitted",
                "robot_context_exhausted",
            ):
                if key in batch.non_tensor_batch:
                    metrics[f"{prefix}/{key}_mean"] = float(
                        np.mean(
                            np.asarray(batch.non_tensor_batch[key], dtype=float)[
                                indices
                            ]
                        )
                    )
    metrics.update(compute_timing_metrics(view, timing_raw))
    metrics.update(compute_throughout_metrics(view, timing_raw, n_gpus))
    return metrics


def scalar_metrics(metrics):
    """Compute update ratios and emit one canonical name per dashboard metric."""
    metrics = dict(metrics)
    if "robot/error_positive_filtered_requests" in metrics:
        candidates = (
            metrics["robot/success_eligible_requests"]
            + metrics["robot/failure_eligible_requests"]
        )
        metrics["robot/error_positive_filtered_ratio"] = metrics[
            "robot/error_positive_filtered_requests"
        ] / max(1, candidates)
    for outcome, sign in (("success", "negative"), ("failure", "positive")):
        key = f"robot/{outcome}_{sign}_filtered_requests"
        if key in metrics:
            metrics[f"robot/{outcome}_{sign}_adv_filtered_ratio"] = metrics[key] / max(
                1, metrics[f"robot/{outcome}_eligible_requests"]
            )
    for scope in ("all_failed_length", "all_failed_length_selected"):
        key = f"robot/{scope}"
        if f"{key}_requests" in metrics:
            count = metrics[f"{key}_requests"]
            metrics[f"{key}_positive_adv_rate"] = metrics[
                f"{key}_positive_requests"
            ] / max(1, count)

    aliases = {
        "robot/native_success_rate": "reward/success_rate",
        "robot/return_mean": "reward/terminal/mean",
        "robot/value_queue_s": "robot/value_queue_s/mean",
        "robot/value_review_s": "robot/value_review_s/mean",
        "reward/false_success_rate": "reward/outcome/false_success_rate",
        "reward/budget_failure_rate": "reward/outcome/budget_failure_rate",
        "reward/outcome/success_rate": "reward/success_rate",
    }
    percentiles = {"avg": "mean", "tp50": "p50", "tp95": "p95", "tp99": "p99"}
    canonical = {}
    for key, value in metrics.items():
        name = key
        if name.startswith(("fully_async/progress/", "fully_async/difficulty/")):
            name = name.removeprefix("fully_async/")
        elif name.startswith("fully_async/processing_time/"):
            stat = name.removeprefix("fully_async/processing_time/")
            name = (
                f"timing_s/agent_loop/generate_sequences/{percentiles.get(stat, stat)}"
            )
        name = aliases.get(name, name)
        # An existing canonical entry wins over its rollout/legacy alias,
        # regardless of dictionary insertion order. Do not deduplicate by value:
        # recent windows and consumed batches are distinct cohorts.
        if name == key or name not in canonical:
            canonical[name] = value

    return {
        key: int(value)
        if isinstance(value, numbers.Integral)
        else float(value)
        if isinstance(value, numbers.Real)
        else value
        for key, value in canonical.items()
    }
