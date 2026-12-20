"""Robot LLM-GAE and exact-request bookkeeping, independent of the simulator.

The append-only PyRUA transcript is already an exact-prefix pack: a selected
request is trained at its original position, never re-rendered from messages.
"""

import hashlib
import math
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np
import torch

SCHEMA = "robot-pyrua/v1"
CAPABILITIES = {
    "native_success": True,
    "false_success_finish": True,
    "budget_exhaustion": True,
    "audited_code_errors": True,
    "malformed_tool_format": True,
    "late_request_cost": True,
    "missed_finish": False,
    "post_success_cost": False,
    "physical_action_cost": False,
    "physical_action_budget": False,
    "failed_physical_action_cost": False,
    "staged_reward": False,
    "goal_booleans": False,
}


class CyclingStarts:
    """Uniform shuffled cycles, with a resumable cursor independent of prefetch."""

    def __init__(self, size, seed=17):
        if size < 1:
            raise ValueError("The filtered start pool is empty")
        self.rng = random.Random(seed)
        self.order = list(range(size))
        self.cursor = size

    def next_index(self):
        if self.cursor == len(self.order):
            self.rng.shuffle(self.order)
            self.cursor = 0
        index = self.order[self.cursor]
        self.cursor += 1
        return index

    def state_dict(self):
        return dict(
            schema=SCHEMA,
            order=self.order.copy(),
            cursor=self.cursor,
            rng=self.rng.getstate(),
        )

    def load_state_dict(self, value):
        if value.get("schema") != SCHEMA or sorted(value["order"]) != list(
            range(len(self.order))
        ):
            raise ValueError("Incompatible cycling-start sampler checkpoint")
        self.order = list(value["order"])
        self.cursor = value["cursor"]
        self.rng.setstate(value["rng"])


def abnormal_length_stop(requests):
    """A generation limit without a tool action is not a voluntary finish."""
    if not len(requests):
        return False
    final = requests[-1]
    return (
        final.get("stop_reason") == "length"
        and not final.get("calls")
        and not final.get("generation_context_limited", False)
    )


def infrastructure_failure(episode):
    return not episode.get("environment_success") and bool(
        episode.get("infrastructure_error")
        or episode.get("environment_error")
        or episode.get("reason")
        in {
            "infrastructure_error",
            "simulator_error",
            "simulator_crash",
            "transport_error",
            "rpc_error",
            "service_unavailable",
            "startup_timeout",
        }
    )


def terminal_outcome(episode, *, exhausted=False, length_stop=False, requests=()):
    """Host outcomes only; a model's claim of being stuck is never an exemption."""
    if episode.get("environment_success"):
        return "success", 1.0
    if infrastructure_failure(episode):
        raise ValueError("Infrastructure failures are not policy reward examples")
    finish = episode.get("finish") or {}
    if finish.get("status") == "success":
        return "false_success", -0.4
    if finish:
        return "early_stop", -0.2
    invalid = {"syntax_invalid", "runtime_invalid", "format", "memory_limit"}
    repeated_errors = len(requests) >= 3 and all(
        q.get("format_error") or code_label(q.get("calls", []))["category"] in invalid
        for q in requests[-3:]
    )
    if (
        length_stop
        or repeated_errors
        or episode.get("reason")
        in {"code_error", "code_memory_limit", "protocol_error"}
    ):
        return "code_failure", -0.2
    if (
        exhausted
        or episode.get("action_budget_exhausted")
        or episode.get("reason")
        in {"timeout", "action_budget_exhausted", "budget_or_success"}
    ):
        return "budget_failure", 0.0
    return "early_stop", -0.2


def terminal_return(
    episode,
    *,
    exhausted=False,
    length_stop=False,
    requests=(),
):
    return terminal_outcome(
        episode, exhausted=exhausted, length_stop=length_stop, requests=requests
    )[1]


# PyRUA uses the model's <function=name>/<parameter=name> dialect. Validate
# the generated text independently of the tolerant tool parser.
_TOOL_TAG = re.compile(r"</?(?:tool_call|function|parameter)\b")
_TOOL_ENVELOPE = re.compile(
    r"<tool_call>\s*<function=(python|finish)>\s*(.*?)\s*</function>\s*</tool_call>",
    re.S,
)
_PARAMETER = re.compile(r"<parameter=(\w+)>(.*?)</parameter>\s*", re.S)


def audit_tool_xml(q, tokenizer):
    """Check the original generation once, including old replay without an audit."""
    text = (
        tokenizer.decode(q["token_ids"], skip_special_tokens=False)
        .strip()
        .removesuffix("<|im_end|>")
        .strip()
    )
    calls = q.get("calls", [])
    first = _TOOL_TAG.search(text)
    match = _TOOL_ENVELOPE.fullmatch(text, first.start()) if first else None
    valid = False
    if match and len(calls) == 1 and calls[0].get("name") == match[1]:
        name, body = match.groups()
        args = calls[0].get("arguments")
        expected = {"code"} if name == "python" else {"status", "summary"}
        parsed = {}
        pos = 0
        while param := _PARAMETER.match(body, pos):
            key, value = param.groups()
            if key in parsed or _TOOL_TAG.search(value) or not value.strip():
                break
            parsed[key] = value.strip()
            pos = param.end()
        valid = (
            pos == len(body)
            and parsed.keys() == expected
            and isinstance(args, dict)
            and args.keys() == expected
            and all(
                isinstance(args[k], str) and args[k].strip() == v
                for k, v in parsed.items()
            )
            and (
                name != "finish" or parsed["status"] in {"success", "failure", "stuck"}
            )
            and not calls[0].get("invalid_arguments")
        )
    q["standard_xml"] = valid
    q["format_error"] = bool(q.get("format_error") or (not valid and (first or calls)))


def positive_credit_allowed(q):
    """Block positive credit only for explicit protocol or attributable code errors."""
    if q.get("standard_xml") is False or q.get("format_error"):
        return False
    calls = q.get("calls", [])
    if len(calls) > 1 or any(
        call.get("invalid_arguments") or call.get("name") not in ("python", "finish")
        for call in calls
    ):
        return False
    return code_label(calls)["category"] not in {
        "format",
        "syntax_invalid",
        "runtime_invalid",
        "mixed_effect_error",
        "memory_limit",
    }


def code_label(calls):
    """Use execution receipts only. Missing/truncated effect evidence stays unknown."""
    best = dict(category="ok", cost=0.0, no_effect=False)
    for call in calls:
        result = call.get("result")
        if not isinstance(result, dict):
            continue
        if call.get("name") not in ("python", "finish") or call.get(
            "invalid_arguments"
        ):
            label = dict(category="format", cost=0.5, no_effect=True)
        elif call.get("name") != "python":
            continue
        else:
            if result.get("termination_reason") == "action_budget_exhausted":
                # A valid cell can hit the action limit before its later
                # primitives run. Do not turn that boundary into a code cost.
                continue
            if (
                result.get("termination_reason") == "code_memory_limit"
                and isinstance(result.get("memory_limit"), dict)
                and result["memory_limit"].get("rss_bytes", 0)
                > result["memory_limit"].get("limit_bytes", float("inf"))
            ):
                # External watchdog measured a cell resource violation. Physical
                # effects before termination are unknown; never claim no effect.
                label = dict(category="memory_limit", cost=0.5, no_effect=False)
                if label["cost"] >= (best.get("cost") or 0):
                    best = label
                continue
            exc = result.get("exception")
            if not exc:
                # An RPC/budget/environment refusal is not a code error.
                if result.get("error"):
                    best = dict(category="unknown", cost=None, no_effect=False)
                continue
            types = re.findall(r"(?:^|\n)([A-Za-z_][\w.]*)(?::|$)", str(exc))
            kind = types[-1].rsplit(".", 1)[-1] if types else ""
            if kind in ("SyntaxError", "IndentationError", "TabError"):
                label = dict(category="syntax_invalid", cost=1.0, no_effect=True)
            elif (
                kind
                in (
                    "TimeoutError",
                    "CellTimeout",
                    "SystemExit",
                    "MemoryError",
                    "KeyboardInterrupt",
                )
                or not kind
            ):
                label = dict(category="unknown", cost=None, no_effect=False)
            elif kind in ("RuntimeError", "AssertionError") and any(
                x in str(exc).lower()
                for x in (
                    "collision",
                    "unreachable",
                    "joint_limit",
                    "contact_detected",
                    "contact_stall",
                    "controller_rejected",
                    "workspace",
                    "inverse_kinematics",
                    "ik_fail",
                    "emergency_limit",
                )
            ):
                label = dict(category="physical_failure", cost=0.0, no_effect=False)
            elif isinstance(result.get("primitive_calls"), list):
                effect = bool(result["primitive_calls"])
                label = dict(
                    category="mixed_effect_error" if effect else "runtime_invalid",
                    cost=0.25 if effect else 0.5,
                    no_effect=not effect,
                )
            else:
                label = dict(category="unknown", cost=None, no_effect=False)
        if label["cost"] is None:
            if not best.get("cost"):
                best = label
        elif label["cost"] >= (best.get("cost") or 0):
            best = label
    return best


def request_cost_options(algorithm):
    cost = float(algorithm.get("robot_request_cost", 0.0))
    after = algorithm.get("robot_request_cost_after", 30)
    if not math.isfinite(cost) or cost < 0:
        raise ValueError("robot_request_cost must be finite and nonnegative")
    if isinstance(after, bool) or not isinstance(after, int) or after < 0:
        raise ValueError("robot_request_cost_after must be a nonnegative integer")
    return dict(request_cost=cost, request_cost_after=after)


def trajectory_reward(rows, terminal, *, request_cost=0.0, request_cost_after=30):
    """Allocate per-request charges. Format errors never consume the shared cap.

    The same allocated charges feed GAE, group returns and dashboard metrics.
    They are always recomputed from raw records, including replay records.
    """
    costs, components = [], dict(request=0.0, format=0.0, code=0.0)
    remaining = 0.30 if terminal == 1.0 else 0.10
    for i, q in enumerate(rows, 1):
        late = q.get("request_index", i) > request_cost_after
        label = code_label(q.get("calls", []))["category"]
        fmt = 0.02 if q.get("format_error") or label == "format" else 0.0
        code = {
            "syntax_invalid": 0.03,
            "runtime_invalid": 0.02,
            "mixed_effect_error": 0.01,
            "memory_limit": 0.02,
        }.get(label, 0.0)
        # Always charge the format fee. Only the excess of an overlapping
        # code error counts toward the shared cap (no double charging).
        request = request_cost if terminal == 1.0 and late else 0.0
        code = max(0.0, code - fmt)
        total = request + code
        factor = min(1.0, remaining / total) if total else 0.0
        charges = dict(request=request * factor, format=fmt, code=code * factor)
        remaining = max(0.0, remaining - total * factor)
        costs.append(-sum(charges.values()))
        for key, charge in charges.items():
            components[key] -= charge
    return dict(
        terminal=float(terminal),
        costs=costs,
        total=float(terminal) + sum(costs),
        **components,
    )


def request_gae(values, reward, costs, lam=0.9):
    if not 0 <= lam <= 1:
        raise ValueError("GAE lambda must be in [0, 1]")
    # The critic reports the state AFTER each request. Use the preceding post-state
    # as this request's baseline; the first request uses a fixed zero baseline.
    # This is an approximation to the initial value, independent of its action.
    # The final request bootstraps from the native terminal return, not the last
    # post-state. All-zero values (critic disabled/fallback) retain zero-V GAE.
    if len(values) != len(costs):
        raise ValueError("Each request needs one post-state value and cost")
    out, acc = [0.0] * len(values), 0.0
    for t in reversed(range(len(values))):
        current = values[t - 1] if t else 0.0
        nxt = reward if t + 1 == len(values) else values[t]
        acc = costs[t] + nxt - current + lam * acc
        out[t] = acc
    return out


@dataclass
class AlignmentState:
    schema: str = SCHEMA
    sigma: float | None = None
    valid_trajectories: int = 0
    collection_round: int = 0
    optimizer_updates: int = 0

    def state_dict(self):
        # Publication is synchronous after every actual update in this adapter.
        return dict(asdict(self), published_version=self.optimizer_updates)

    @classmethod
    def restore(cls, value):
        if value.get("schema") != SCHEMA:
            raise ValueError("Incompatible Robot checkpoint schema; start a new run")
        value = dict(value)
        published = value.pop("published_version", value["optimizer_updates"])
        if published != value["optimizer_updates"]:
            raise ValueError("Robot checkpoint publication/update counters disagree")
        return cls(**value)

    def advantages(
        self,
        requests,
        rewards,
        group_ids,
        values,
        lam=0.9,
        *,
        scale=None,
        request_cost=0.0,
        request_cost_after=30,
    ):
        raw = []
        totals = []
        for rows, reward, vs in zip(requests, rewards, values, strict=True):
            if len(vs) != len(rows) or any(
                not math.isfinite(v) or not 0 <= v <= 1 for v in vs
            ):
                raise ValueError(
                    "LLM values must cover every request with finite probabilities"
                )
            costs = trajectory_reward(
                rows,
                reward,
                request_cost=request_cost,
                request_cost_after=request_cost_after,
            )["costs"]
            raw.append(request_gae(vs, reward, costs, lam))
            totals.append(reward + sum(costs))
        groups = {}
        for i, key in enumerate(group_ids):
            groups.setdefault(key, []).append(i)
        for members in groups.values():
            # Source LLMCritic uses zero_singletons=True.
            base = sum(totals[i] for i in members) / len(members)
            for i in members:
                mean = sum(raw[i]) / len(raw[i]) if raw[i] else 0.0
                raw[i] = (
                    [totals[i] - base + a - mean for a in raw[i]]
                    if len(members) > 1
                    else [0.0] * len(raw[i])
                )
        flat = [a for row in raw for a in row]
        mean = sum(flat) / max(1, len(flat))
        std = math.sqrt(sum((a - mean) ** 2 for a in flat) / max(1, len(flat)))
        used = self.sigma if self.sigma is not None else std or 1.0
        if scale is not None:
            used = scale
        # Match critic_cotrain.ema_std (standard deviation, not variance).
        new_sigma = (
            (0.9 * self.sigma + 0.1 * std if self.sigma is not None else std)
            if std
            else used
        )
        if scale is None:
            self.sigma = new_sigma
        return [[a / used for a in row] for row in raw], {
            "robot/adv_std": std,
            "robot/sigma": used,
            "robot/raw_adv_count": len(flat),
            "robot/raw_adv_mean": mean,
        }


def eligible_requests(rows, hard_max_tokens=None):
    return [
        q
        for q in rows
        if q["end"] > q["start"]
        and (
            hard_max_tokens is None
            or len(q["prompt_token_ids"]) + len(q["token_ids"]) <= hard_max_tokens
        )
    ]


def select_requests(rows, identity, cap=8, hard_max_tokens=None):
    eligible = eligible_requests(rows, hard_max_tokens)
    seed = int.from_bytes(
        hashlib.sha256(f"per_request_v1:{identity}".encode()).digest()[:8], "big"
    )
    count = len(eligible) if cap == -1 else min(cap, len(eligible))
    if cap == 0 or cap < -1:
        raise ValueError("max_training_requests must be positive or -1")
    chosen = sorted(random.Random(seed).sample(range(len(eligible)), count))
    return (
        [eligible[i] for i in chosen],
        len(eligible) / count if count else 1.0,
        sum(q["end"] - q["start"] for q in eligible),
    )


def request_sampling_options(algorithm):
    """Uniform request sampling shared by LIBERO and RoboTwin."""
    return dict(
        outcome_adv_filter=algorithm.get("robot_outcome_adv_filter", True),
        max_requests=algorithm.get("robot_max_training_requests", 8),
    )


def prepare_batch(
    batch,
    state,
    current_version,
    *,
    tokenizer=None,
    outcome_adv_filter=False,
    max_requests=8,
    max_staleness=2,
    lam=0.9,
    max_context_tokens=None,
    advantage_scale=None,
    request_cost=0.0,
    request_cost_after=30,
):
    """Mask an existing exact-prefix carrier; group/trajectory count never changes."""
    if max_requests == 0 or max_requests < -1:
        raise ValueError("max_training_requests must be positive or -1")
    rows = batch.non_tensor_batch["robot_requests"]
    rewards = [float(x) for x in batch.non_tensor_batch["robot_return"]]
    for qs in rows:
        for q in qs:
            if "standard_xml" not in q and tokenizer is not None:
                audit_tool_xml(q, tokenizer)
    episodes = batch.non_tensor_batch["robot_episode"]
    reasons = batch.non_tensor_batch.get("robot_termination_reason", [None] * len(rows))
    exhausted = batch.non_tensor_batch.get(
        "robot_budget_exhausted", [False] * len(rows)
    )
    outcomes = [
        terminal_outcome(
            ep,
            requests=qs,
            length_stop=abnormal_length_stop(qs),
            exhausted=bool(expired)
            or reason in {"turn_limit", "context_limit", "timeout"}
            or (
                not ep.get("finish")
                and any(
                    "budget exhausted" in str(c.get("result", {}))
                    for q in qs
                    for c in q.get("calls", [])
                )
            ),
        )
        for ep, qs, reason, expired in zip(
            episodes, rows, reasons, exhausted, strict=True
        )
    ]
    rewards = [base for _, base in outcomes]
    batch.non_tensor_batch["robot_return"] = np.asarray(rewards)
    batch.non_tensor_batch["robot_outcome"] = np.asarray(
        [name for name, _ in outcomes], dtype=object
    )
    values = batch.non_tensor_batch["robot_values"]
    advs, metrics = state.advantages(
        rows,
        rewards,
        batch.non_tensor_batch["uid"],
        values,
        lam,
        scale=advantage_scale,
        request_cost=request_cost,
        request_cost_after=request_cost_after,
    )
    shape = batch.batch["response_mask"].shape
    fields = {
        k: torch.zeros(shape, dtype=torch.float32)
        for k in (
            "robot_weights",
            "robot_credit",
            "advantages",
        )
    }
    mask = torch.zeros_like(batch.batch["response_mask"])
    full_width = batch.batch["input_ids"].shape[1]
    eligible = [eligible_requests(qs, max_context_tokens or full_width) for qs in rows]
    original_mask = batch.batch["response_mask"]
    selected_n = eligible_n = trainable_n = empty_n = stale_n = unknown_n = valid = 0
    success_selected = failure_selected = 0
    # Group membership and advantages are those actually used after replay.
    successful_groups = {
        uid
        for uid, reward in zip(batch.non_tensor_batch["uid"], rewards, strict=True)
        if reward == 1.0
    }
    for scope in ("all_failed_length", "all_failed_length_selected"):
        metrics[f"robot/{scope}_requests"] = 0
        metrics[f"robot/{scope}_positive_requests"] = 0
    for key in (
        "error_positive_filtered_requests",
        "positive_adv_mass",
        "negative_adv_mass",
    ):
        metrics[f"robot/{key}"] = 0.0
    if outcome_adv_filter:
        metrics["robot/success_negative_filtered_requests"] = 0
        metrics["robot/failure_positive_filtered_requests"] = 0
    replay_bypass_n = 0
    version_lags = []
    code_categories = Counter()
    for i, (qs, advantages) in enumerate(zip(rows, advs, strict=True)):
        replay = bool(
            batch.non_tensor_batch.get("robot_replay", [False] * len(rows))[i]
        )
        if replay:
            # Only explicitly injected, native-success carriers bypass age and
            # unknown-version credit masks. Never relabel their true versions.
            episode = batch.non_tensor_batch["robot_episode"][i]
            if (
                rewards[i] != 1.0
                or not episode.get("environment_success")
                or not batch.non_tensor_batch["robot_replay_source"][i]
            ):
                raise ValueError(
                    "Replay credit bypass requires a verified native-success carrier"
                )
        candidates = eligible[i]
        full_tokens = sum(q["end"] - q["start"] for q in candidates)
        identity = str(batch.non_tensor_batch["robot_output"][i])
        valid += int(full_tokens > 0)
        eligible_n += sum(q["end"] > q["start"] for q in qs)
        by_index = {q["request_index"]: a for q, a in zip(qs, advantages, strict=True)}
        # Compute credit for the entire candidate pool before spending the request
        # budget. Zero-advantage or fully masked requests must not occupy a slot.
        trainable = []
        signals = {}
        for q in candidates:
            start, end = q["start"], q["end"]
            if not 0 <= start < end <= shape[1] or end - start != len(q["token_ids"]):
                raise ValueError("Request token span is invalid")
            versions = q.get("token_versions") or [None] * (end - start)
            if len(versions) != end - start:
                raise ValueError(
                    "Policy versions are not aligned with generated tokens"
                )
            keep_credit = torch.tensor(
                [
                    type(v) is int and 0 <= current_version - v <= max_staleness
                    for v in versions
                ]
            )
            if replay:
                # A cache may contain post-checkpoint data after a rewind.
                # Exempt old/unknown versions, not known future versions.
                allowed = torch.tensor(
                    [type(v) is not int or v <= current_version for v in versions]
                )
                replay_bypass_n += int((~keep_credit & allowed).sum())
                keep_credit |= allowed
            stale_n += sum(
                type(v) is int and current_version - v > max_staleness for v in versions
            )
            unknown_n += sum(type(v) is not int for v in versions)
            version_lags.extend(current_version - v for v in versions if type(v) is int)
            a = by_index[q["request_index"]]
            label = code_label(q.get("calls", []))
            if a > 0 and not positive_credit_allowed(q):
                metrics["robot/error_positive_filtered_requests"] += 1
                a = 0.0
                keep_credit.zero_()
            elif outcome_adv_filter and (
                (rewards[i] == 1.0 and a < 0) or (rewards[i] != 1.0 and a > 0)
            ):
                # Use the trained carrier's native outcome after replay, never
                # its shaped return or the fresh trajectory it replaced.
                key = "success_negative" if a < 0 else "failure_positive"
                metrics[f"robot/{key}_filtered_requests"] += 1
                a = 0.0
                keep_credit.zero_()
            if a and keep_credit.any():
                trainable.append(q)
                signals[q["request_index"]] = (a, keep_credit, label["category"])
        trainable_n += len(trainable)
        empty_n += int(not trainable)
        selected, weight, _ = select_requests(trainable, identity, cap=max_requests)
        # Inclusion correction uses the filtered pool, while full_tokens and the
        # valid trajectory count retain the original objective's normalization.
        selected_indices = {q["request_index"] for q in selected}
        if batch.non_tensor_batch["uid"][
            i
        ] not in successful_groups and abnormal_length_stop(qs):
            positive = int(advantages[-1] > 0)
            metrics["robot/all_failed_length_requests"] += 1
            metrics["robot/all_failed_length_positive_requests"] += positive
            if qs[-1]["request_index"] in selected_indices:
                metrics["robot/all_failed_length_selected_requests"] += 1
                metrics["robot/all_failed_length_selected_positive_requests"] += (
                    positive
                )
        success_selected += len(selected) if rewards[i] == 1.0 else 0
        failure_selected += len(selected) if rewards[i] != 1.0 else 0
        actual = batch.batch["input_ids"][i][
            batch.batch["attention_mask"][i].bool()
        ].tolist()
        initial_len = len(actual) - int(
            batch.batch["attention_mask"][i, -shape[1] :].sum()
        )
        for q in selected:
            start, end = q["start"], q["end"]
            if (
                actual[: initial_len + start] != q["prompt_token_ids"]
                or actual[initial_len + start : initial_len + end] != q["token_ids"]
            ):
                raise ValueError(
                    "Request is not an exact prefix of its training carrier"
                )
            if not original_mask[i, start:end].all():
                raise ValueError("Request spans include non-assistant tokens")
            if not torch.allclose(
                batch.batch["rollout_log_probs"][i, start:end],
                torch.tensor(q["sampled_logprobs"]),
                atol=1e-6,
            ):
                raise ValueError("Sampler probabilities differ from request record")
            a, keep_credit, category = signals[q["request_index"]]
            code_categories[category] += 1
            sign = "positive" if a > 0 else "negative"
            metrics[f"robot/{sign}_adv_mass"] += (
                abs(a) * keep_credit.sum().item() * weight / max(1, full_tokens)
            )
            mask[i, start:end] = 1
            fields["advantages"][i, start:end] = a
            fields["robot_credit"][i, start:end] = keep_credit.float()
            fields["robot_weights"][i, start:end] = weight / max(1, full_tokens)
            selected_n += 1
    state.valid_trajectories += valid
    batch.batch["response_mask"] = mask
    for key, value in fields.items():
        batch.batch[key] = value
    batch.batch["old_log_probs"] = batch.batch["rollout_log_probs"]
    batch.batch["returns"] = batch.batch["advantages"].clone()
    batch.meta_info["robot_valid_trajectories"] = max(1, valid)
    batch.meta_info["robot_lr_scale"] = min(1.0, state.valid_trajectories / 512)
    signal = bool(((fields["advantages"] * fields["robot_credit"]) != 0).any())
    metrics.update(
        {
            "robot/selected_requests": selected_n,
            "robot/trainable_requests": trainable_n,
            "robot/no_trainable_trajectories": empty_n,
            "robot/success_selected_requests": success_selected,
            "robot/failure_selected_requests": failure_selected,
            "robot/success_eligible_requests": sum(
                len(qs)
                for qs, reward in zip(eligible, rewards, strict=True)
                if reward == 1.0
            ),
            "robot/failure_eligible_requests": sum(
                len(qs)
                for qs, reward in zip(eligible, rewards, strict=True)
                if reward != 1.0
            ),
            "robot/eligible_requests": eligible_n,
            "robot/stale_tokens": stale_n,
            "robot/unknown_version_tokens": unknown_n,
            "replay/credit_bypassed_tokens": replay_bypass_n,
            "robot/version_lag_mean": float(np.mean(version_lags))
            if version_lags
            else 0.0,
            "robot/version_lag_max": max(version_lags, default=0),
            "robot/valid_trajectories": valid,
            "robot/zero_signal": int(not signal),
            "robot/return_mean": float(np.mean(rewards)),
            "robot/native_success_rate": float(
                np.mean(
                    batch.non_tensor_batch.get(
                        "robot_fresh_success", np.array(rewards) == 1
                    )
                )
            ),
            "robot/value_fallback_rate": float(
                np.mean(batch.non_tensor_batch["robot_value_fallback"])
            ),
        }
    )
    metrics.update(
        {
            "robot/code_" + category: code_categories[category]
            for category in (
                "ok",
                "unknown",
                "format",
                "syntax_invalid",
                "runtime_invalid",
                "mixed_effect_error",
                "memory_limit",
            )
        }
    )
    for key in (
        "robot_value_queue_s",
        "robot_value_review_s",
        "robot_context_exhausted",
    ):
        if key in batch.non_tensor_batch:
            metrics["robot/" + key.removeprefix("robot_")] = float(
                np.mean(batch.non_tensor_batch[key])
            )
    return batch, signal, metrics
