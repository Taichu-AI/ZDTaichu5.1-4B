"""Optional verl AgentLoop retaining one isolated robot session for the full rollout."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from omegaconf import OmegaConf
from PIL import Image
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse

from .session import EpisodeError, EpisodeProcess, EpisodeUnavailable


def decode_images(values):
    return [Image.open(io.BytesIO(base64.b64decode(value))).convert("RGB") for value in values]


class RobotAgentLoop(ToolAgentLoop):
    # Registered by agent_loop.yaml. A @register decorator would overwrite
    # that entry (including episode_config) on the first lazy Hydra import.
    def __init__(
        self, *args, episode_config: dict, output_root: str, settle_tool_timeout=False, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.episode_config = (
            OmegaConf.to_container(episode_config, resolve=True)
            if OmegaConf.is_config(episode_config)
            else dict(episode_config)
        )
        self.output_root = output_root
        self._sessions = {}
        self.settle_tool_timeout = settle_tool_timeout
        if settle_tool_timeout and self.enable_continuous_token:
            raise ValueError("Tool timeout settlement requires append-only response tokens")

    async def _call_tool(self, tool_call, tools_kwargs, agent_data):
        active = agent_data._active_tools
        if tool_call.name not in active:
            return ToolResponse(text="Unknown tool; use python or finish."), 0.0, {}
        try:
            parameters = json.loads(tool_call.arguments)
            if not isinstance(parameters, dict):
                raise ValueError("Arguments must be a JSON object")
            if tool_call.name == "python" and not isinstance(parameters.get("code"), str):
                raise ValueError("python requires a code string")
            if tool_call.name == "finish" and (
                parameters.get("status") not in ("success", "failure", "stuck")
                or not isinstance(parameters.get("summary"), str)
            ):
                raise ValueError("finish requires status and summary")
        except (ValueError, TypeError) as error:
            return ToolResponse(text=f"Invalid tool arguments: {error}"), 0.0, {}
        session = self._sessions[agent_data.request_id]
        result = await asyncio.to_thread(session.execute, tool_call.name, parameters)
        session.latest = result["episode"]
        images = (
            decode_images(result["images"])
            if self.episode_config.get("include_images", True)
            else []
        )
        return ToolResponse(text=json.dumps(result["result"], default=str), image=images), 0.0, {}

    async def _handle_processing_tools_state(self, agent_data):
        # Physical actions and Python cells must execute in order, never asyncio.gather.
        messages, images = [], []
        session = self._sessions[agent_data.request_id]
        for call in agent_data.tool_calls:
            response, _, _ = await self._call_tool(call, {}, agent_data)
            text = response.text or ""
            if len(text) > self.max_tool_response_length:
                text = text[: self.max_tool_response_length] + "\n[truncated]"
            message = dict(role="tool", content=text)
            if call.tool_call_id is not None:
                message["tool_call_id"] = call.tool_call_id
            messages.append(message)
            images.extend(response.image or [])
            if getattr(session, "latest", {}).get("terminal"):
                break
        if images:
            # One image placeholder for EACH camera, matching the processor inputs.
            messages.append(
                dict(
                    role="user",
                    content=[
                        {"type": "text", "text": "Images returned by the robot tools."},
                        *[{"type": "image"} for _ in images],
                    ],
                )
            )
        previous = list(agent_data.messages)
        agent_data.messages.extend(messages)
        if self.enable_continuous_token and not images:
            merged, mask, logprobs = await self.ct_merge_non_assistant_msg(
                previous,
                agent_data.messages,
                agent_data.prompt_ids,
                agent_data.response_mask,
                agent_data.response_logprobs or None,
                tools=agent_data._active_tool_schemas,
            )
            agent_data.prompt_ids = merged.token_ids
            agent_data.response_mask = mask
            if agent_data.response_logprobs:
                agent_data.response_logprobs = logprobs or []
        else:
            tokens = await self.apply_chat_template(
                messages,
                images=images or None,
                mm_processor_kwargs=agent_data.mm_processor_kwargs,
                remove_system_prompt=True,
            )
            # Preserve the observations even when they exhaust the rollout budget.
            room = max(0, self.response_length - len(agent_data.response_mask))
            if len(tokens) > room and images:
                raise EpisodeError(
                    "Image observation exceeds token budget; increase response_length"
                )
            tokens = tokens[:room]
            agent_data.prompt_ids.extend(tokens)
            agent_data.response_mask.extend([0] * len(tokens))
            if agent_data.response_logprobs:
                agent_data.response_logprobs.extend([0.0] * len(tokens))
        agent_data.image_data = [*(agent_data.image_data or []), *images]
        agent_data.user_turns += 1
        if (
            getattr(session, "latest", {}).get("terminal")
            or len(agent_data.response_mask) >= self.response_length
        ):
            return AgentState.TERMINATED
        return AgentState.GENERATING

    async def run(self, sampling_params: dict, **kwargs) -> AgentLoopOutput:
        config = dict(self.episode_config)
        row = (kwargs.get("extra_info") or {}).get("robot_episode", {})
        if set(row) - {"robot", "cell"}:
            raise ValueError("Per-row robot_episode may only override robot and cell")
        config.update({key: value for key, value in row.items() if key != "cell"})
        config["cell"] = {**config["cell"], **row.get("cell", {})}
        request_id = uuid4().hex
        session = EpisodeProcess(config, output_root=self.output_root)
        started = time.monotonic()
        clean = False
        try:
            ready = await asyncio.to_thread(session.start)
            self._sessions[request_id] = session
            images = decode_images(ready["images"]) if config.get("include_images", True) else []
            if images and self.processor is None:
                raise ValueError("Robot images require a multimodal model/processor")
            messages = list(kwargs.get("raw_prompt", []))
            # Dataset prompts may supply text instructions; initial camera frames
            # and the actual task/API prompt come from this newly reset environment.
            for message in messages:
                if not isinstance(message.get("content"), str):
                    raise ValueError("Dataset raw_prompt must be text-only; worker supplies images")
            messages.append(
                dict(
                    role="user",
                    content=[
                        {"type": "text", "text": ready["prompt"]},
                        *[{"type": "image"} for _ in images],
                    ]
                    if images
                    else ready["prompt"],
                )
            )
            data = AgentData(
                messages=messages,
                image_data=images,
                video_data=None,
                audio_data=None,
                mm_processor_kwargs=self._get_mm_processor_kwargs(),
                metrics={},
                request_id=request_id,
                tools_kwargs={},
            )
            schemas = [
                OpenAIFunctionToolSchema.model_validate(
                    dict(
                        type="function",
                        function=dict(
                            name=tool["name"],
                            description=tool["description"],
                            parameters=tool["input_schema"],
                        ),
                    )
                )
                for tool in ready["tools"]
            ]
            data._active_tools = {s.function.name: SimpleNamespace(tool_schema=s) for s in schemas}
            data._active_tool_schemas = [s.model_dump(exclude_none=True) for s in schemas]
            state = await self._handle_pending_state(data, sampling_params)
            policy_started = time.monotonic()
            deadline = policy_started + float(config.get("budget_s", 1200))
            reason = "finished"
            outcome = None
            while state != AgentState.TERMINATED:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    reason = "timeout"
                    break
                generating = state == AgentState.GENERATING
                if generating and self.settle_tool_timeout:
                    # A turn's observations are appended only after all its tools return.
                    # Keep the token boundary and the last confirmed environment together.
                    confirmed = getattr(session, "latest", ready["episode"])
                    prompt_end = len(data.prompt_ids)
                    response_end = len(data.response_mask)
                    logprobs_end = len(data.response_logprobs)
                    assistant_turns = data.assistant_turns
                    routed_experts = data.routed_experts
                    extra_fields = data.extra_fields.copy()
                operation = (
                    self._handle_generating_state(data, sampling_params)
                    if generating
                    else self._handle_processing_tools_state(data)
                )
                try:
                    state = await asyncio.wait_for(operation, timeout=remaining)
                except TimeoutError as error:
                    if not generating:
                        if not self.settle_tool_timeout:
                            raise EpisodeError(
                                "Robot execution did not finish within the episode deadline"
                            ) from error
                        # The tool thread may still be inside an RPC. Stop the process
                        # before reporting the last completed turn. Never query it here.
                        await asyncio.to_thread(session.close, abort=True)
                        del data.prompt_ids[prompt_end:]
                        del data.response_mask[response_end:]
                        del data.response_logprobs[logprobs_end:]
                        data.assistant_turns = assistant_turns
                        data.routed_experts = routed_experts
                        outcome = dict(
                            confirmed,
                            reason="timeout",
                            terminal=True,
                            interrupted_tool=True,
                            confirmed_wall_s=confirmed.get("wall_s"),
                            wall_s=time.monotonic() - policy_started,
                        )
                        data.extra_fields = extra_fields
                        data.extra_fields["robot_confirmed_assistant_turns"] = assistant_turns
                        target = Path(ready["output"]) / "episode-result.json"
                        target.write_text(json.dumps(outcome, indent=2, default=str) + "\n")
                    reason = "timeout"
                    break
            if outcome is None:
                outcome = await asyncio.to_thread(session.call, "result", reason=reason)
                clean = True
            length = len(data.response_mask)
            if reason == "timeout" and not any(data.response_mask):
                raise EpisodeUnavailable("Episode timed out before a completed model turn")
            if not length:
                raise EpisodeError("No model tokens returned; episode cannot be used for training")
            if data.response_logprobs and len(data.response_logprobs) != length:
                raise EpisodeError("Generated logprobs are not aligned with rollout tokens")
            response_ids = data.prompt_ids[-length:] if length else []
            prompt_ids = data.prompt_ids[:-length] if length else data.prompt_ids
            return AgentLoopOutput(
                prompt_ids=prompt_ids,
                response_ids=response_ids[: self.response_length],
                response_mask=data.response_mask[: self.response_length],
                response_logprobs=data.response_logprobs[: self.response_length] or None,
                multi_modal_data={"images": data.image_data} if data.image_data else {},
                mm_processor_kwargs=data.mm_processor_kwargs,
                routed_experts=(
                    data.routed_experts[: len(prompt_ids) + self.response_length]
                    if data.routed_experts is not None
                    else None
                ),
                reward_score=outcome["reward"],
                num_turns=data.user_turns + data.assistant_turns,
                metrics={
                    "generate_sequences": data.metrics.get("generate_sequences", 0),
                    "tool_calls": data.metrics.get("tool_calls", 0),
                },
                extra_fields={
                    **data.extra_fields,
                    "robot_episode": outcome,
                    "robot_output": ready["output"],
                    "total_wall_s": time.monotonic() - started,
                },
            )
        finally:
            self._sessions.pop(request_id, None)
            await asyncio.to_thread(session.close, abort=not clean)
