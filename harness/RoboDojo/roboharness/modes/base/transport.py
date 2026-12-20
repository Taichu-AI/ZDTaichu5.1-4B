"""Chat-completions transport for independently served, trained Actor models."""

import base64
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time

import httpx


class BaseChatTransport:
    """Accept the base harness request without introducing a provider-specific prompt."""

    def __init__(self, directory, config, model, role="actor", post=None):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.config = copy.deepcopy(config)
        self.model, self.role, self.count = model, role, 0
        self.base_url = self.config["base_url"].rstrip("/")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("base_url must be an HTTP(S) URL")
        env = self.config.get("api_key_env")
        self.key = os.environ.get(env, "") if env else self.config.get("api_key", "")
        if env and not self.key:
            raise ValueError("configured API key environment variable is empty")
        # Environment proxies are never inherited; an explicit "proxy" applies to model requests only.
        proxy = self.config.get("proxy")
        if proxy is not None and not (
            isinstance(proxy, str)
            and proxy.startswith(("http://", "https://", "socks5://"))
        ):
            raise ValueError("proxy must be an http(s):// or socks5:// URL")
        self.client = (
            httpx.Client(trust_env=False, proxy=proxy) if post is None else None
        )
        self.post = post or self.client.post

    def _safe(self, value):
        if isinstance(value, dict):
            return {k: self._safe(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._safe(v) for v in value]
        if isinstance(value, str) and self.key:
            return value.replace(self.key, "[REDACTED]")
        return value

    def _write(self, path, value):
        path.write_text(
            json.dumps(self._safe(value), ensure_ascii=False, indent=2) + "\n"
        )

    def __call__(self, _url, body, timeout):
        timeout = min(float(timeout), 180.0)
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        request = copy.deepcopy(body)
        request["model"] = self.model
        request.pop("reasoning_effort", None)
        request["max_tokens"] = request.pop(
            "max_completion_tokens", request.get("max_tokens", 8192)
        )
        request.setdefault("tool_choice", "auto")
        sampling = self.config.get("sampling", {})
        for key in ("temperature", "top_p", "max_tokens"):
            if key in self.config:
                request[key] = self.config[key]
            if key in sampling:
                request[key] = sampling[key]
        for key in ("chat_template_kwargs", "enable_thinking", "thinking_token_budget"):
            if key in self.config:
                request[key] = copy.deepcopy(self.config[key])

        self.count += 1
        prefix = self.root / f"{self.count:03d}"
        # Archive original image bytes before trimming the model request. Never resize.
        log = copy.deepcopy(request)
        parts, logged_parts = [], []
        for message, logged in zip(
            request.get("messages", []), log.get("messages", [])
        ):
            if not isinstance(message.get("content"), list):
                continue
            for part, logged_part in zip(message["content"], logged["content"]):
                if part.get("type") != "image_url":
                    continue
                parts.append(part)
                logged_parts.append(logged_part)
                url = part["image_url"]["url"]
                if url.startswith("artifact:"):
                    raw = Path(url[9:]).read_bytes()
                    part["image_url"]["url"] = (
                        "data:image/png;base64," + base64.b64encode(raw).decode()
                    )
                elif url.startswith("data:"):
                    raw = base64.b64decode(url.split(",", 1)[1], validate=True)
                else:
                    continue
                path = self.root / "images" / (hashlib.sha256(raw).hexdigest() + ".png")
                path.parent.mkdir(exist_ok=True)
                if not path.exists():
                    path.write_bytes(raw)
                logged_part["image_url"]["url"] = "artifact:" + str(path.resolve())
        omitted = max(0, len(parts) - 50)
        if omitted:
            self._write(prefix.with_suffix(".images.json"), logged_parts)
        for part, logged_part in zip(parts[:omitted], logged_parts[:omitted]):
            for target in (part, logged_part):
                target.clear()
                target.update(
                    type="text",
                    text="[Older image omitted from this request; original retained on disk.]",
                )
        self._write(prefix.with_suffix(".request.json"), log)
        headers = {"Authorization": "Bearer " + self.key} if self.key else {}
        endpoint = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else self.base_url + "/chat/completions"
        )
        started = time.monotonic()
        meta = dict(
            model=self.model,
            role=self.role,
            images_sent=len(parts) - omitted,
            images_omitted=omitted,
        )
        try:
            response = self.post(
                endpoint, headers=headers, json=request, timeout=timeout
            )
            status = response.status_code
            if status != 200:
                payload = {"error": {"message": f"Model HTTP status {status}"}}
            else:
                try:
                    payload = self._safe(response.json())
                except ValueError:
                    status, payload = (
                        502,
                        {"error": {"message": "Non-JSON model response"}},
                    )
                if not isinstance(payload, dict):
                    status, payload = (
                        502,
                        {"error": {"message": "Invalid model response object"}},
                    )
            self._write(prefix.with_suffix(".response.json"), payload)
            meta.update(http_status=status, usage=payload.get("usage"))
            return status, payload
        except (httpx.TimeoutException, TimeoutError):
            meta["error"] = "Model request timed out"
            raise TimeoutError("Model request timed out") from None
        except Exception:
            meta["error"] = "Model transport failed"
            raise RuntimeError("Model transport failed") from None
        finally:
            meta["elapsed_s"] = time.monotonic() - started
            self._write(prefix.with_suffix(".meta.json"), meta)

    def close(self):
        if self.client is not None:
            self.client.close()
