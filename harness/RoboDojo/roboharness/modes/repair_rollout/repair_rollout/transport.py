"""Independent chat-completions transport for Judge models such as Qwen."""

import copy
import json
from pathlib import Path
import time

import httpx

from .contracts import write_json


class ChatTransport:
    def __init__(self, directory, config, model, role="judge"):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.config, self.model, self.role = dict(config), model, role
        self.client = httpx.Client(trust_env=False)
        self.count = 0

    def __call__(self, _url, body, timeout):
        # Reuse the proven image-to-artifact logger, not its GPT-only protocol.
        request = copy.deepcopy(body)
        request.pop("reasoning_effort", None)
        request["max_tokens"] = request.pop("max_completion_tokens", 8192)
        request["enable_thinking"] = bool(self.config.get("enable_thinking", False))
        self.count += 1
        prefix = self.root / f"{self.count:03d}"
        log = copy.deepcopy(request)
        import base64
        import hashlib

        for message in log["messages"]:
            if isinstance(message.get("content"), list):
                for part in message["content"]:
                    if part.get("type") == "image_url" and part["image_url"][
                        "url"
                    ].startswith("data:"):
                        raw = base64.b64decode(
                            part["image_url"]["url"].split(",", 1)[1]
                        )
                        path = (
                            self.root
                            / "images"
                            / (hashlib.sha256(raw).hexdigest() + ".png")
                        )
                        path.parent.mkdir(exist_ok=True)
                        if not path.exists():
                            path.write_bytes(raw)
                        part["image_url"]["url"] = "artifact:" + str(path.resolve())
        write_json(prefix.with_suffix(".request.json"), log)
        key = self.config["api_key"]
        headers = {"api-key": key, "Authorization": "Bearer " + key}
        started = time.monotonic()
        response = self.client.post(
            self.config["base_url"].rstrip("/") + "/chat/completions",
            headers=headers,
            json=request,
            timeout=timeout,
        )
        try:
            payload = response.json()
        except ValueError:
            payload = {"error": {"message": "Non-JSON provider response"}}
        safe = json.dumps(payload, ensure_ascii=False).replace(key, "[REDACTED]")
        prefix.with_suffix(".response.json").write_text(safe + "\n")
        write_json(
            prefix.with_suffix(".meta.json"),
            dict(
                model=self.model,
                role=self.role,
                http_status=response.status_code,
                elapsed_s=time.monotonic() - started,
                enable_thinking=request["enable_thinking"],
            ),
        )
        return response.status_code, payload

    def close(self):
        self.client.close()
