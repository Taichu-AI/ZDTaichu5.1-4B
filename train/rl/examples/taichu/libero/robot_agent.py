"""Training-only recorder. PyRUA/RPent tools and simulator code are unchanged."""

import asyncio
import hashlib
import json
import time
from pathlib import Path

from pyrualean.integrations.verl.session import EpisodeError, EpisodeUnavailable

from examples.taichu.libero.agent_loop import (
    RobotTrainingAgentLoop,
    _make_episode_process,
)
from examples.taichu.libero.robot_evidence import json_safe_evidence
from verl.experimental.agent_loop.tool_agent_loop import AgentState
from verl.experimental.fully_async_policy.robot_progress import (
    task_key,
    trajectory_progress,
)
from verl.trainer.ppo.robot_policy import (
    CAPABILITIES,
    SCHEMA,
    abnormal_length_stop,
    audit_tool_xml,
    code_label,
    infrastructure_failure,
    terminal_outcome,
    terminal_return,
)


class RecordingClient:
    def __init__(self, client, owner):
        self.client, self.owner = client, owner

    def __getattr__(self, key):
        return getattr(self.client, key)

    async def generate(self, *args, **kwargs):
        prompt = list(kwargs["prompt_ids"])
        images = list(kwargs.get("image_data") or [])
        spans = getattr(self.owner, "current_prompt_assistant_spans", [])
        if spans:
            kwargs["mm_processor_kwargs"] = dict(
                kwargs.get("mm_processor_kwargs") or {}, _verl_assistant_spans=spans
            )
        output = await self.client.generate(*args, **kwargs)
        row = self.owner.current_request
        tokens = list(output.token_ids)
        if len(output.log_probs or []) != len(tokens):
            raise EpisodeError("Robot requires every sampled token's log probability")
        fields = output.extra_fields
        row.update(
            prompt_token_ids=prompt,
            token_ids=tokens,
            sampled_logprobs=list(output.log_probs or []),
            token_versions=fields.get("token_versions", [None] * len(tokens)),
            sampling=dict(kwargs["sampling_params"]),
            stop_reason=output.stop_reason,
        )
        # Persist original observations once per content hash, before any tool runs.
        session = self.owner._sessions[self.owner.current_agent_id]
        store = session.output / "training-images"
        store.mkdir(exist_ok=True)
        paths, hashes = [], []
        for img in images:
            cached = self.owner.image_cache.get(id(img))
            if cached is not None:
                paths.append(cached[1])
                hashes.append(cached[2])
                continue
            rgb = img.convert("RGB")
            digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            path = store / (digest + ".png")
            if not path.exists():
                rgb.save(path)
            paths.append(str(path))
            hashes.append(digest)
            self.owner.image_cache[id(img)] = (img, str(path), digest)
        row.update(image_paths=paths, image_hashes=hashes)
        return output


class RobotLiberoAgentLoop(RobotTrainingAgentLoop):
    robot_name = "libero"

    def __init__(self, *args, value_critic, compact_artifacts=False, **kwargs):
        super().__init__(*args, **kwargs)
        from pyrualean.integrations.verl import agent_loop as robot_agent_loop

        robot_agent_loop.EpisodeProcess = _make_episode_process
        if self.enable_continuous_token:
            raise ValueError("Robot requires append-only tokens")
        self.settle_tool_timeout = True
        self.max_context_tokens = int(
            self.rollout_config.max_model_len
            or (self.prompt_length + self.response_length)
        )
        self.value_critic = dict(value_critic) if value_critic is not None else None
        self.server_manager = RecordingClient(self.server_manager, self)
        self.requests = []
        self.context_exhausted = False
        self.image_cache = {}
        self.compact_artifacts = compact_artifacts and self.robot_name == "libero"

    async def _handle_pending_state(self, agent_data, sampling_params):
        # RobotTrainingAgentLoop may retry an unavailable simulator in the same loop instance.
        self.requests.clear()
        self.turn_limit_reached = False
        self.context_exhausted = False
        self.image_cache.clear()
        return await super()._handle_pending_state(agent_data, sampling_params)

    async def _handle_generating_state(
        self, agent_data, sampling_params, ignore_termination=False
    ):
        self.current_agent_id = agent_data.request_id
        start = len(agent_data.response_mask)
        initial_len = len(agent_data.prompt_ids) - start
        self.current_prompt_assistant_spans = [
            [initial_len + q["start"], initial_len + q["end"]] for q in self.requests
        ]
        row = dict(
            request_index=agent_data.assistant_turns + 1,
            start=start,
            calls=[],
            format_error=False,
        )
        self.current_request = row
        remaining = min(
            self.max_context_tokens - len(agent_data.prompt_ids),
            self.response_length - len(agent_data.response_mask),
        )
        if remaining <= 0:
            self.context_exhausted = True
            return AgentState.TERMINATED
        turn_limit = min(int(sampling_params.get("max_tokens", 16384)), 16384)
        params = dict(sampling_params, max_tokens=min(turn_limit, remaining))
        if self.robot_name in ("libero", "RoboTwin"):
            # The backend reports "length" for both limits. The overall budget wins ties.
            row["generation_context_limited"] = remaining <= turn_limit
        state = await super()._handle_generating_state(
            agent_data, params, ignore_termination
        )
        row["end"] = len(agent_data.response_mask)
        # A cancelled generation is never appended. Confirmed response spans and tokens must agree.
        n = row["end"] - start
        for key in (
            "token_ids",
            "sampled_logprobs",
            "token_versions",
        ):
            if key in row:
                row[key] = row[key][:n]
        if n:
            self.requests.append(row)
        if (
            len(agent_data.prompt_ids) >= self.max_context_tokens
            or len(agent_data.response_mask) >= self.response_length
        ):
            self.context_exhausted = True
        if not agent_data.tool_calls:
            text = self.tokenizer.decode(row.get("token_ids", []))
            row["format_error"] = any(
                x in text for x in ("<tool_call>", "<function=", "<parameter=")
            )
            if row.get("stop_reason") == "length":
                row["format_error"] = True
        return state

    async def _call_tool(self, tool_call, tools_kwargs, agent_data):
        response, reward, metrics = await super()._call_tool(
            tool_call, tools_kwargs, agent_data
        )
        try:
            result = json.loads(response.text or "{}")
        except ValueError:
            result = {"text": response.text}
        try:
            arguments = json.loads(tool_call.arguments)
        except (TypeError, ValueError):
            arguments = tool_call.arguments
        invalid = (response.text or "").startswith(
            ("Invalid tool arguments:", "Unknown tool;")
        )
        invalid |= (
            tool_call.name == "python"
            and isinstance(arguments, dict)
            and not str(arguments.get("code", "")).strip()
        )
        if self.requests:
            self.requests[-1]["calls"].append(
                dict(
                    name=tool_call.name,
                    arguments=arguments,
                    result=result,
                    invalid_arguments=invalid,
                    images=response.image or [],
                )
            )
            self.requests[-1]["format_error"] |= invalid
        return response, reward, metrics

    async def _handle_processing_tools_state(self, agent_data):
        try:
            state = await super()._handle_processing_tools_state(agent_data)
            # The generic assistant cap stops before parsing the last tool call.
            # Apply this cap after execution so the final action can still succeed.
            limit = getattr(self, "episode_config", {}).get("max_policy_requests")
            if (
                limit
                and state == AgentState.GENERATING
                and agent_data.assistant_turns >= limit
            ):
                self.turn_limit_reached = True
                return AgentState.TERMINATED
            # Text observations can fill the budget and terminate before the next generation.
            if self.robot_name in ("libero", "RoboTwin") and (
                len(agent_data.response_mask) >= self.response_length
                or len(agent_data.prompt_ids) >= self.max_context_tokens
            ):
                self.context_exhausted = True
            return state
        except EpisodeError as error:
            if not str(error).startswith("Image observation exceeds token budget"):
                raise
            self.context_exhausted = True
            return AgentState.TERMINATED

    async def run(self, sampling_params, **kwargs):
        validating = bool(kwargs.pop("__validate__", False))
        row_config = (kwargs.get("extra_info") or {}).get("robot_episode", {})
        base_config = getattr(self, "episode_config", {})
        identity_config = {
            **base_config,
            **row_config,
            "cell": {**base_config.get("cell", {}), **row_config.get("cell", {})},
        }
        progress_task = task_key(identity_config)
        self._validation_episode = validating
        if getattr(self, "compact_artifacts", False):
            self.episode_config["compact_artifacts"] = not validating
        warm_retry = bool(kwargs.pop("__validation_warm_retry__", False))
        if validating:
            # Each loop instance owns one trajectory. Validation needs only the
            # measured outcome; never construct evidence or submit a critic job.
            self.value_critic = None
            self.sim_rpc_retries = 0
            if warm_retry and self.sim_pool_reuse:
                # Retry a failed LIBERO or RoboTwin case in a clean simulator. Other robots keep warm-only retries.
                key = (
                    "sim_pool_force_fresh"
                    if self.robot_name in ("libero", "RoboTwin")
                    else "sim_pool_require_reuse"
                )
                self.episode_config[key] = True
        output = await super().run(sampling_params, **kwargs)
        # PyRUA adds this internal rollback marker only when a tool times out.
        # Consume it on both paths so validation samples share the same schema.
        confirmed = output.extra_fields.pop("robot_confirmed_assistant_turns", None)
        if validating:
            success = float(
                bool(output.extra_fields["robot_episode"].get("environment_success"))
            )
            output.reward_score = success
            output.extra_fields["reward_extra_info"] = {
                "acc": success,
                "native_reward": success,
            }
            identity = progress_task
            if identity is not None:
                output.extra_fields["reward_extra_info"]["native_task_key"] = identity
            return output
        root = Path(output.extra_fields["robot_output"])
        episode = output.extra_fields["robot_episode"]
        if infrastructure_failure(episode):
            # The manager retries/skips this whole group before it enters the queue.
            raise EpisodeUnavailable(f"Infrastructure failure: {episode.get('reason')}")
        rows = [
            q
            for q in self.requests
            if q["end"] <= len(output.response_ids)
            and (confirmed is None or q["request_index"] <= confirmed)
        ]
        if not rows:
            raise EpisodeError("No confirmed Robot training requests")
        for q in rows:
            audit_tool_xml(q, self.tokenizer)
        compact = getattr(self, "compact_artifacts", False)
        # Every policy request, including no-tool replies, has its own evidence turn.
        review = None
        if self.value_critic is not None:
            # Review measured post-request state and milestone retention.
            from uuid import uuid4

            from examples.taichu.libero.robot_evidence import build_evidence

            review = root / "dsh" / uuid4().hex[:12]
            task = review / "task"

            # The measured state after a turn lives on the last tool result of
            # that turn; it is what milestone retention is judged from.
            def turn_state(request):
                for call in reversed(request["calls"]):
                    result = call.get("result")
                    if isinstance(result, dict) and isinstance(
                        result.get("state"), dict
                    ):
                        return result["state"]
                return {}

            turns_with_state = [
                dict(turn=q["request_index"], calls=q["calls"], state=turn_state(q))
                for q in rows
            ]
            await asyncio.to_thread(
                build_evidence, root, task, turns_with_state, episode
            )
        turn_limit = getattr(self, "turn_limit_reached", False)
        exhausted = (
            turn_limit or self.context_exhausted or episode.get("reason") == "timeout"
        )
        if not episode.get("finish"):
            exhausted |= episode.get(
                "reason"
            ) == "budget_or_success" and not episode.get("environment_success")
            exhausted |= any(
                "budget exhausted" in str(c.get("result", {}))
                for q in rows
                for c in q["calls"]
            )
        length_stop = self.robot_name in (
            "libero",
            "RoboTwin",
        ) and abnormal_length_stop(rows)
        output.reward_score = terminal_return(
            episode,
            exhausted=exhausted,
            length_stop=length_stop,
            requests=rows,
        )
        serial_rows = [
            {
                **q,
                "code_label": code_label(q["calls"]),
                "calls": [
                    json_safe_evidence({k: v for k, v in c.items() if k != "images"})
                    for c in q["calls"]
                ],
            }
            for q in rows
        ]
        meta = output.extra_fields
        meta.pop("token_versions", None)
        meta.update(
            robot_schema=SCHEMA,
            robot_requests=serial_rows,
            robot_return=output.reward_score,
            robot_values=[0.0] * len(rows),
            robot_value_fallback=0,
            robot_value_disabled=int(self.value_critic is None),
            robot_value_queue_s=0.0,
            robot_value_review_s=0.0,
            robot_value_join_wait_s=0.0,
            robot_value_early_submitted=0,
            robot_value_pending=dict(
                review_dir=str(review),
                indices=[q["request_index"] for q in rows],
                config=self.value_critic,
                compact_artifacts=compact,
                submitted_at=time.time(),
            )
            if self.value_critic is not None
            else None,
            reward_extra_info={
                "acc": float(bool(episode.get("environment_success"))),
                "native_reward": float(bool(episode.get("environment_success"))),
                "robot_return": output.reward_score,
            },
            robot_context_exhausted=bool(self.context_exhausted),
            robot_budget_exhausted=bool(exhausted),
            robot_termination_reason=(
                "turn_limit"
                if turn_limit
                else "context_limit"
                if self.context_exhausted
                else episode.get("reason", "ordinary_failure")
            ),
        )
        meta["robot_progress"] = trajectory_progress(rows, episode, task=progress_task)
        meta["robot_outcome"] = terminal_outcome(
            episode,
            exhausted=exhausted,
            length_stop=length_stop,
            requests=rows,
        )[0]
        (root / "training-requests.json").write_text(
            json.dumps(
                dict(
                    schema=SCHEMA,
                    requests=serial_rows,
                    reward=output.reward_score,
                    budget_exhausted=bool(exhausted),
                    termination_reason=meta["robot_termination_reason"],
                    capabilities=CAPABILITIES,
                    value_critic_enabled=self.value_critic is not None,
                ),
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
        if self.value_critic is not None and kwargs.get("__async_postprocess__", False):
            pool_name = self.config.async_training.get("robot_value_pool_name")
            if pool_name:
                from examples.taichu.libero.value_pool import submit_early_review

                submit_early_review(meta, pool_name)
        if self.value_critic is not None and not kwargs.get(
            "__async_postprocess__", False
        ):
            from examples.taichu.libero.value_pool import review_slots

            async with review_slots(int(self.value_critic.get("max_concurrent", 4))):
                from examples.taichu.libero.robot_critic import review_episode

                config = dict(self.value_critic)
                config.pop("version", None)
                report = await review_episode(
                    str(review / "task"),
                    episode_id=root.name,
                    n_turns=len(rows),
                    # Keep logs and the patch beside the review, not inside the
                    # read-only evidence the reviewer is confined to.
                    log_dir=review,
                    **config,
                )
            if compact:
                from examples.taichu.libero.value_pool import cleanup_review

                await asyncio.to_thread(cleanup_review, review)
            meta.update(
                robot_values=report["values"],
                robot_value_fallback=int(report["zero_fallback"]),
                robot_value_review_s=report["wall_s"],
                robot_value_pending=None,
            )
            if not report["zero_fallback"]:
                # Two diagnostics that catch the failure modes this reviewer exists
                # to avoid: a curve with no interior structure (step-like) gives the
                # policy no gradient before the last turn, and a review that never
                # held a milestone cannot be attributing credit to physical events.
                curve = report.get("curve") or {}
                meta.update(
                    robot_value_step_like=int(bool(curve.get("step_like"))),
                    robot_value_range=float(curve.get("v_range") or 0.0),
                    robot_value_milestones=len(report.get("milestones") or []),
                    robot_value_events=len(set(report.get("events") or [])),
                )
        return output
