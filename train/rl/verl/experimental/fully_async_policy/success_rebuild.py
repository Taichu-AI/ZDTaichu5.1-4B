"""Reconstruct historical carriers from audited recorder tokens and PNGs only."""

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from tensordict import TensorDict

from verl import DataProto


def read_json(path):
    content = Path(path).read_bytes()
    try:
        import orjson

        return orjson.loads(content), content
    except ImportError:
        return json.loads(content), content


def check_episode(root, layout, *, max_version=None, check_images=True):
    """Strictly verify stored prefix/probability/observation evidence; no retokenization."""
    root = Path(root)
    episode, _ = read_json(root / "episode-result.json")
    if episode.get("environment_success") is not True:
        raise ValueError("Not a native environment success")
    trace, content = read_json(root / "training-requests.json")
    if trace.get("reward") != 1.0 or trace.get("schema") != "robot-pyrua/v1":
        raise ValueError("Missing original successful training recorder")
    qs = trace["requests"]
    if not qs or qs[0]["start"] != 0:
        raise ValueError("Missing first request")
    seq = qs[-1]["prompt_token_ids"] + qs[-1]["token_ids"]
    prompt_n = len(qs[0]["prompt_token_ids"])
    if (
        prompt_n > layout["prompt_length"]
        or len(seq) - prompt_n > layout["response_length"]
    ):
        raise ValueError("Original carrier exceeds current padding lengths")
    previous_end = 0
    last_images = qs[-1]["image_paths"]
    last_hashes = qs[-1]["image_hashes"]
    if len(last_images) != len(last_hashes):
        raise ValueError("Incomplete image identities")
    for i, q in enumerate(qs):
        prompt, tokens = q["prompt_token_ids"], q["token_ids"]
        start, end = q["start"], q["end"]
        if (
            q["request_index"] != i + 1
            or start < previous_end
            or end <= start
            or end - start != len(tokens)
            or prompt_n + start != len(prompt)
            or seq[: len(prompt)] != prompt
            or seq[len(prompt) : len(prompt) + len(tokens)] != tokens
        ):
            raise ValueError("Not an exact-prefix request chain")
        previous_end = end
        probs, versions = q["sampled_logprobs"], q["token_versions"]
        if len(probs) != len(tokens) or any(
            not math.isfinite(v) or v > 0 for v in probs
        ):
            raise ValueError("Missing/invalid behaviour probabilities")
        if len(versions) != len(tokens) or any(
            v is not None and type(v) is not int for v in versions
        ):
            raise ValueError("Invalid original policy versions")
        if max_version is not None and any(
            type(v) is int and v > max_version for v in versions
        ):
            raise ValueError("Generated after requested resume policy version")
        if (
            last_images[: len(q["image_paths"])] != q["image_paths"]
            or last_hashes[: len(q["image_hashes"])] != q["image_hashes"]
        ):
            raise ValueError("Image history is not a prefix")
    if check_images:
        seen = set()
        for path, digest in zip(last_images, last_hashes, strict=True):
            if (path, digest) in seen:
                continue
            with Image.open(path) as source:
                rgb = source.convert("RGB")
                actual = hashlib.sha256(
                    str(rgb.size).encode() + rgb.tobytes()
                ).hexdigest()
            if actual != digest:
                raise ValueError("Original observation image hash mismatch")
            seen.add((path, digest))
    disabled = not trace.get("value_critic_enabled", True)
    reports = sorted(
        (root / "dsh").glob("*/value-report.json"),
        key=lambda p: p.stat().st_mtime_ns,
        reverse=True,
    )
    if disabled:
        report = dict(values=[0.0] * len(qs), zero_fallback=False)
    elif reports:
        report, _ = read_json(reports[0])
    else:
        raise ValueError("Missing original critic values")
    values = report["values"]
    if len(values) != len(qs) or any(
        not math.isfinite(v) or not 0 <= v <= 1 for v in values
    ):
        raise ValueError("Original critic does not cover the recorded requests")
    return dict(
        episode=episode,
        trace=trace,
        sequence=seq,
        prompt_length=prompt_n,
        report=report,
        trace_sha256=hashlib.sha256(content).hexdigest(),
    )


class HistoricalCarrierBuilder:
    """Load preprocessing code, never model weights; reuse real agent-loop helpers."""

    def __init__(self, model_path, mm_processor_kwargs=None):
        from verl.experimental.agent_loop.agent_loop import AgentLoopWorker
        from verl.utils import hf_processor, hf_tokenizer

        self.processor = hf_processor(
            model_path, trust_remote_code=True, local_files_only=True
        )
        self.tokenizer = hf_tokenizer(
            model_path, trust_remote_code=True, local_files_only=True
        )
        if (
            self.processor is None
            or self.processor.__class__.__name__ != "ZDTaichu5_1_Processor"
        ):
            raise ValueError(
                "Historical LIBERO replay needs the original Taichu processor"
            )
        self.worker = object.__new__(AgentLoopWorker)
        self.worker.processor, self.worker.tokenizer = self.processor, self.tokenizer
        self.worker.mm_processor_kwargs = dict(mm_processor_kwargs or {})

    def build(self, descriptor):
        checked = check_episode(descriptor["episode"], descriptor["layout"])
        if checked["trace_sha256"] != descriptor["trace_sha256"]:
            raise ValueError("Historical recorder changed after import")
        episode, trace, seq = checked["episode"], checked["trace"], checked["sequence"]
        qs, initial = trace["requests"], checked["prompt_length"]
        layout = descriptor["layout"]
        prompt_w, response_w = layout["prompt_length"], layout["response_length"]
        left, response_n = prompt_w - initial, len(seq) - initial
        total = prompt_w + response_w
        pad_id = self.tokenizer.pad_token_id
        ids = torch.full((1, total), pad_id, dtype=torch.long)
        ids[0, left : left + len(seq)] = torch.tensor(seq)
        attention = torch.zeros_like(ids)
        attention[0, left : left + len(seq)] = 1
        response_mask = torch.zeros((1, response_w), dtype=torch.long)
        logprobs = torch.zeros((1, response_w), dtype=torch.float32)
        for q in qs:
            start, end = q["start"], q["end"]
            response_mask[0, start:end] = 1
            logprobs[0, start:end] = torch.tensor(q["sampled_logprobs"])
        assistant = torch.cat(
            [torch.zeros((1, prompt_w), dtype=torch.long), response_mask], dim=1
        )
        images = []
        try:
            for path in qs[-1]["image_paths"]:
                with Image.open(path) as source:
                    images.append(source.convert("RGB"))
            output = SimpleNamespace(
                multi_modal_data=dict(images=images),
                mm_processor_kwargs=self.worker.mm_processor_kwargs,
            )
            with torch.no_grad():
                mm = self.worker._compute_multi_modal_inputs(output, ids, assistant)
                positions = self.worker._compute_position_ids(ids, attention, mm)
            mm["mm_token_type_ids"] = mm["mm_token_type_ids"][:, attention[0].bool()]
        finally:
            for image in images:
                image.close()
        scores = torch.zeros((1, response_w), dtype=torch.float32)
        scores[0, response_n - 1] = 1.0
        known = [v for q in qs for v in q["token_versions"] if type(v) is int]
        meta = dict(
            uid="historical",
            robot_output=descriptor["episode"],
            robot_episode=episode,
            robot_schema=trace["schema"],
            robot_requests=qs,
            robot_return=1.0,
            robot_values=checked["report"]["values"],
            robot_value_fallback=int(checked["report"].get("zero_fallback", False)),
            robot_value_disabled=int(not trace.get("value_critic_enabled", True)),
            min_global_steps=min(known) if known else None,
            max_global_steps=max(known) if known else None,
            multi_modal_inputs=mm,
            __num_turns__=len(qs),
        )
        curve = checked["report"].get("curve", {})
        meta.update(
            robot_value_step_like=int(bool(curve.get("step_like"))),
            robot_value_range=float(curve.get("v_range") or 0.0),
            robot_value_milestones=len(checked["report"].get("milestones") or []),
            robot_value_events=len(set(checked["report"].get("events") or [])),
            robot_context_exhausted=trace.get("termination_reason") == "context_limit",
        )
        arrays = {}
        for key, value in meta.items():
            arr = np.empty(1, dtype=object)
            arr[0] = value
            arrays[key] = arr
        batch = TensorDict(
            dict(
                prompts=ids[:, :prompt_w].clone(),
                responses=ids[:, prompt_w:].clone(),
                input_ids=ids,
                attention_mask=attention,
                position_ids=positions,
                response_mask=response_mask,
                rollout_log_probs=logprobs,
                rm_scores=scores,
            ),
            batch_size=[1],
        )
        return DataProto(batch=batch, non_tensor_batch=arrays)
