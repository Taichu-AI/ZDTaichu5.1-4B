"""Offline supervision decisions. Audit metadata never enters actor messages."""

import copy
import hashlib
import json
from pathlib import Path

POLICY = "conservative-turn-mask-v1"


def annotate_sample(sample, trajectory):
    """Whole-episode success is eligibility, not proof every decision is correct."""
    sample = copy.deepcopy(sample)
    steps = {s["assistant_message"]: s for s in trajectory["steps"]}
    start = trajectory["training_start_message"]
    annotations = []
    for i, message in enumerate(sample["messages"]):
        if message["role"] != "assistant":
            continue
        step = steps.get(i)
        status, reason, locked = (
            "review",
            "semantic_correctness_and_necessity_not_reviewed",
            False,
        )
        if i < start:
            status, reason, locked = (
                "context_only",
                "historical_prefix_not_a_continuation_target",
                True,
            )
        elif step and step["result"].get("exception"):
            status, reason, locked = (
                "context_only",
                "execution_exception_whole_assistant_turn_masked",
                True,
            )
        else:
            following = sample["messages"][i + 1 :]
            feedback = []
            rejected = False
            for item in following:
                if item["role"] == "assistant":
                    break
                if (
                    item["role"] == "user"
                    and item.get("content")
                    == "Use Observation / Reasoning and one tool call in this reply."
                ):
                    rejected = True
                if item["role"] == "tool" and isinstance(item.get("content"), str):
                    feedback.append(item["content"])
                    if not step:
                        try:
                            payload = json.loads(item["content"])
                        except (ValueError, TypeError):
                            payload = None
                        if isinstance(payload, dict) and payload.get("error"):
                            rejected = True
            if not step and message.get("tool_calls"):
                for call in message["tool_calls"]:
                    try:
                        fn = call["function"]
                        args = json.loads(fn["arguments"])
                        if not isinstance(args, dict):
                            rejected = True
                        elif fn["name"] == "python":
                            rejected |= set(args) != {"code"} or not isinstance(
                                args["code"], str
                            )
                        elif fn["name"] == "complete":
                            rejected |= set(args) != {"summary"} or not isinstance(
                                args["summary"], str
                            )
                        elif fn["name"] not in ("read_skill", "list_skills"):
                            rejected = True
                    except (ValueError, TypeError, KeyError):
                        rejected = True
            if rejected or any(text.startswith("Not executed:") for text in feedback):
                status, reason, locked = (
                    "context_only",
                    "protocol_rejected_not_executed",
                    True,
                )
        annotations.append(
            dict(
                message_index=i,
                step=step["index"] if step else None,
                status=status,
                reason=reason,
                source="deterministic:" + POLICY,
                locked=locked,
                evidence=[
                    dict(
                        kind="trajectory",
                        source_sha256=sample["source_sha256"],
                        assistant_message=i,
                    )
                ],
            )
        )
    sample["turn_annotations"] = annotations
    sample["training_mask_policy"] = POLICY
    sample["training_start_message"] = start
    return refresh_weights(sample)


def refresh_weights(sample):
    weights = [0] * len(sample["messages"])
    for annotation in sample["turn_annotations"]:
        index = annotation["message_index"]
        if annotation["status"] == "train":
            if annotation.get("locked"):
                raise ValueError(
                    "cannot supervise a mechanically excluded assistant turn"
                )
            if (
                sample["messages"][index]["role"] != "assistant"
                or index < sample["training_start_message"]
            ):
                raise ValueError("cannot supervise non-assistant or historical prefix")
            weights[index] = 1
    sample["message_loss_weights"] = weights
    sample["supervised_assistant_messages"] = sum(weights)
    sample["training_ready"] = bool(sum(weights))
    sample["stepwise_correctness_verified"] = False
    return sample


def annotate_source_sample(trajectory, source_sha256):
    """Original-instruction view: position alone never excludes an assistant."""
    original = copy.deepcopy(trajectory)
    original["training_start_message"] = 0
    sample = annotate_sample(
        dict(
            messages=copy.deepcopy(trajectory["messages"]), source_sha256=source_sha256
        ),
        original,
    )
    sample.update(
        schema="source_turn_sft_v1",
        source_scope="original_messages_v1",
        training_mask_policy="source-all-assistant-mechanical-v1",
        original_continuation_start_message=trajectory.get("training_start_message"),
        teacher_conditioned=False,
    )
    return sample


def source_loss_batch(input_ids, message_spans, sample):
    """Explicit trainer input; token spans come from its actual chat template."""
    if sample.get("source_scope") != "original_messages_v1":
        raise ValueError("source labels cannot be applied to a hindsight view")
    annotations = sample["turn_annotations"]
    indices = [a["message_index"] for a in annotations]
    expected_assistants = {
        i for i, m in enumerate(sample["messages"]) if m["role"] == "assistant"
    }
    if len(indices) != len(set(indices)) or set(indices) != expected_assistants:
        raise ValueError("source annotations must cover every assistant exactly once")
    expected = [0] * len(sample["messages"])
    for a in annotations:
        if (
            a.get("status") not in ("train", "context_only", "review")
            or type(a.get("locked")) is not bool
        ):
            raise ValueError("invalid source annotation")
        if a["locked"] and a["status"] != "context_only":
            raise ValueError("mechanically locked source annotation changed")
        if a["status"] == "train":
            expected[a["message_index"]] = 1
    weights = sample["message_loss_weights"]
    if (
        any(type(w) is not int or w not in (0, 1) for w in weights)
        or weights != expected
    ):
        raise ValueError("source weights differ from approved unlocked annotations")
    return dict(
        input_ids=list(input_ids),
        attention_mask=[1] * len(input_ids),
        labels=labels_from_message_spans(input_ids, message_spans, sample),
    )


def evidence_records(paths):
    if not isinstance(paths, list) or not paths:
        raise ValueError("turn review needs evidence_paths")
    records = []
    for value in paths:
        path = Path(value).resolve()
        if not path.is_file():
            raise ValueError("turn review evidence does not exist: " + str(path))
        records.append(
            dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        )
    return records


def apply_turn_reviews(sample, review):
    """Explicit sidecar, keyed by exact trajectory SHA in collect. No model calls."""
    sample = copy.deepcopy(sample)
    reviewer = review.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("turn review needs a reviewer identity")
    decisions = review.get("turns")
    if not isinstance(decisions, list) or not decisions:
        raise ValueError("turn review needs nonempty turns")
    by_message = {a["message_index"]: a for a in sample["turn_annotations"]}
    seen = set()
    for decision in decisions:
        index = decision.get("message_index")
        if type(index) is not int or index not in by_message or index in seen:
            raise ValueError("unknown, non-assistant or duplicate message_index")
        seen.add(index)
        status = decision.get("status")
        reason = decision.get("reason")
        if (
            status not in ("train", "context_only", "review")
            or not isinstance(reason, str)
            or not reason.strip()
        ):
            raise ValueError("turn review needs valid status and reason")
        original = by_message[index]
        if original["locked"] and status != "context_only":
            raise ValueError("cannot promote mechanically excluded assistant turn")
        evidence = evidence_records(decision.get("evidence_paths"))
        by_message[index] = dict(
            original,
            status=status,
            reason=reason,
            source="explicit_review",
            reviewer=reviewer,
            evidence=evidence,
            previous_annotation=original,
        )
    sample["turn_annotations"] = list(by_message.values())
    return refresh_weights(sample)


def causal_training_examples(sample):
    """One approved assistant target with its exact preceding context, no future."""
    for index, weight in enumerate(sample["message_loss_weights"]):
        if weight:
            if sample["messages"][index]["role"] != "assistant":
                raise ValueError("non-assistant supervision")
            yield dict(
                context=copy.deepcopy(sample["messages"][:index]),
                target=copy.deepcopy(sample["messages"][index]),
                source_sha256=sample["source_sha256"],
                message_index=index,
                teacher_conditioned=sample.get("teacher_conditioned", False),
            )


def labels_from_message_spans(input_ids, message_spans, sample):
    """Trainer adapter: exact chat-template token spans -> actual -100 labels.

    Spans must be supplied by the training tokenizer/template, one [start,end)
    per message in order. No heuristic string search or independent tokenization.
    Tokens outside approved assistant spans (including template prefixes) mask out.
    """
    if len(message_spans) != len(sample["messages"]):
        raise ValueError("one exact token span required per message")
    labels = [-100] * len(input_ids)
    end_previous = 0
    for index, span in enumerate(message_spans):
        if len(span) != 2 or any(type(x) is not int for x in span):
            raise ValueError("invalid token span")
        start, end = span
        if not end_previous <= start <= end <= len(input_ids):
            raise ValueError("overlapping or out-of-range token span")
        end_previous = end
        if sample["message_loss_weights"][index]:
            if sample["messages"][index]["role"] != "assistant":
                raise ValueError("non-assistant supervision")
            labels[start:end] = input_ids[start:end]
    return labels
