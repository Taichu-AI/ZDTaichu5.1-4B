"""Responses transport for Lean's unchanged OpenAI agent loop.

Protocol reference: https://developers.openai.com/api/docs/guides/migrate-to-responses
Native response output (including encrypted reasoning) is replayed intact.
The provider's 50-image ceiling keeps the newest 50, with explicit placeholders;
Lean's original complete transcript and all image artifacts remain on disk.
"""

import base64
import copy
import hashlib
import json
from pathlib import Path
import time
from collections import OrderedDict

import httpx


class ResponsesTransport:
    def __init__(
        self, out, config=None, post=None, *, model=None, reasoning_effort=None
    ):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        if config is None:
            from robodojo_settings import settings

            config = json.loads(Path(settings()["model_config"]).read_text())
        self.config = dict(config)
        if model is not None:
            self.config["model"] = model
        if reasoning_effort is not None:
            self.config["reasoning_effort"] = reasoning_effort
        self.outputs = {}
        self.count = 0
        self.client = (
            httpx.Client(trust_env=False, timeout=180) if post is None else None
        )
        self.post = post
        # History images recur in every request. Cache only artifact references;
        # the exact native request, image cap and transcript remain unchanged.
        self._recorded_images = OrderedDict()

    def fork(self, role):
        """Independent native-output cache for another agent's conversation."""
        return type(self)(self.out / role, config=self.config, post=self.post)

    def close(self):
        """Release this fork's HTTP connection pool when its conversation ends."""
        if self.client is not None:
            self.client.close()

    def native_input(self, messages):
        items = []
        for index, message in enumerate(messages):
            role = message["role"]
            if role == "assistant" and index in self.outputs:
                items.extend(copy.deepcopy(self.outputs[index]))
                continue
            if role == "tool":
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": message["tool_call_id"],
                        "output": message.get("content") or "",
                    }
                )
                continue
            content = message.get("content")
            parts = []
            if isinstance(content, str):
                parts = [
                    {
                        "type": "output_text" if role == "assistant" else "input_text",
                        "text": content,
                    }
                ]
            elif isinstance(content, list):
                for part in content:
                    if part["type"] == "text":
                        parts.append({"type": "input_text", "text": part["text"]})
                    elif part["type"] == "image_url":
                        image = part["image_url"]
                        parts.append(
                            {
                                "type": "input_image",
                                "image_url": image["url"],
                                "detail": image.get("detail", "auto"),
                            }
                        )
                    else:
                        raise ValueError("Unsupported content part " + part["type"])
            if parts:
                items.append({"role": role, "content": parts})
            for call in message.get("tool_calls", []):
                function = call["function"]
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call["id"],
                        "name": function["name"],
                        "arguments": function["arguments"],
                    }
                )
        return items

    def record(self, body):
        body = copy.deepcopy(body)
        for item in body.get("input", []):
            for part in item.get("content", []):
                if not isinstance(part, dict) or part.get("type") != "input_image":
                    continue
                uri = part["image_url"]
                if not uri.startswith("data:image/"):
                    continue
                key = hashlib.sha256(uri.encode()).digest()
                reference = self._recorded_images.get(key)
                if reference is not None:
                    self._recorded_images.move_to_end(key)
                    part["image_url"] = reference
                    continue
                raw = base64.b64decode(uri.split(",", 1)[1])
                digest = hashlib.sha256(raw).hexdigest()
                folder = self.out / "images"
                folder.mkdir(exist_ok=True)
                image = folder / (digest + ".png")
                if not image.exists():
                    image.write_bytes(raw)
                part["image_url"] = "artifact:images/" + image.name
                self._recorded_images[key] = part["image_url"]
                if len(self._recorded_images) > 128:
                    self._recorded_images.popitem(last=False)
        return body

    def __call__(self, _url, chat, timeout_s):
        assert chat["model"] == self.config["model"]
        assert chat["model"] in ("gpt-6.1-sol", "gpt-6-astra")
        effort = self.config.get("reasoning_effort", "low")
        assert chat.get("reasoning_effort") == effort
        body = {
            "model": chat["model"],
            "input": self.native_input(chat["messages"]),
            "tools": [
                {"type": "function", "strict": False, **tool["function"]}
                for tool in chat["tools"]
            ],
            "tool_choice": chat.get("tool_choice", "auto"),
            "reasoning": {"effort": effort},
            "max_output_tokens": chat.get("max_completion_tokens", 8192),
            "store": False,
            "include": ["reasoning.encrypted_content"],
        }
        if isinstance(body["tool_choice"], dict):
            body["tool_choice"] = {
                "type": "function",
                "name": body["tool_choice"]["function"]["name"],
            }
        if "parallel_tool_calls" in chat:
            body["parallel_tool_calls"] = chat["parallel_tool_calls"]
        if "temperature" in chat:
            body["temperature"] = chat["temperature"]
        images = [
            (item["content"], i)
            for item in body["input"]
            for i, part in enumerate(item.get("content", []))
            if isinstance(part, dict) and part.get("type") == "input_image"
        ]
        omitted = max(0, len(images) - 50)
        for content, index in images[:omitted]:
            content[index] = {
                "type": "input_text",
                "text": "[Older image omitted to respect the provider 50-image request limit; associated text and tool results are retained.]",
            }
        self.count += 1
        prefix = self.out / f"{self.count:03d}-{time.time_ns()}"
        prefix.with_suffix(".request.json").write_text(json.dumps(self.record(body)))
        started = time.monotonic()
        if self.post:
            status, payload = self.post(body)
        else:
            response = self.client.post(
                self.config["base_url"].rstrip("/") + "/responses",
                headers={"api-key": self.config["api_key"]},
                json=body,
                timeout=min(timeout_s, 180),
            )
            status = response.status_code
            try:
                payload = response.json()
            except ValueError:
                payload = {"error": {"message": response.text[:1000]}}
        safe = json.dumps(payload).replace(
            self.config.get("api_key", "__NO_KEY__"), "[REDACTED]"
        )
        prefix.with_suffix(".response.json").write_text(safe)
        prefix.with_suffix(".meta.json").write_text(
            json.dumps(
                {
                    "http_status": status,
                    "omitted_old_images": omitted,
                    "native_input_images": len(images) - omitted,
                    "elapsed_s": time.monotonic() - started,
                    "assistant_replay_items": sum(
                        len(x) for x in self.outputs.values()
                    ),
                }
            )
        )
        if status != 200:
            return status, payload
        if payload.get("error"):
            return 502, payload
        outputs = payload.get("output") or []
        self.outputs[len(chat["messages"])] = outputs
        text = "\n".join(
            part.get("text", "")
            for item in outputs
            if item.get("type") == "message"
            for part in item.get("content", [])
            if part.get("type") == "output_text"
        )
        calls = [
            {
                "id": item["call_id"],
                "type": "function",
                "function": {"name": item["name"], "arguments": item["arguments"]},
            }
            for item in outputs
            if item.get("type") == "function_call"
        ]
        message = {"role": "assistant", "content": text or (None if calls else "")}
        if calls:
            message["tool_calls"] = calls
        summary = "\n".join(
            part.get("text", "")
            for item in outputs
            if item.get("type") == "reasoning"
            for part in item.get("summary", [])
        )
        if summary:
            message["reasoning_content"] = summary
        usage = payload.get("usage") or {}
        converted_usage = {
            "prompt_tokens": usage.get("input_tokens", 0),
            "completion_tokens": usage.get("output_tokens", 0),
            "prompt_tokens_details": usage.get("input_tokens_details") or {},
            "completion_tokens_details": usage.get("output_tokens_details") or {},
        }
        finish = "tool_calls" if calls else "stop"
        if payload.get("status") == "incomplete":
            finish = "length"
        return 200, {
            "choices": [{"message": message, "finish_reason": finish}],
            "usage": converted_usage,
        }
