"""Shared DeepSeek Harness connection configuration."""

import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DSH_MODEL = "deepseek-flash"


def _patch_config(endpoint, reasoning_effort, request_timeout):
    disabled = (
        "tool-bash tool-pwsh tool-jobs tool-working-directory tool-fs-search agent-instructions "
        "skill-filesystem tool-skill tool-web tool-subagent tool-subagent-fork tool-subagent-control "
        "tool-workflow session-title-llm session-telemetry-otel remote-access typert-gateway config-editor settings"
    ).split()
    return [
        {
            "id": "agent-default-model",
            "name": "@deepseek-ai/dsh-agent-default-model",
            "config": {
                "provider": "local",
                "model": DSH_MODEL,
                "reasoningEffort": reasoning_effort,
            },
        },
        {
            "id": "llm-pi-ai",
            "name": "@deepseek-ai/dsh-llm-pi-ai",
            "config": {
                "providers": {
                    "local": {
                        "api": "openai-completions",
                        "baseURL": endpoint.rstrip("/"),
                        "apiKeyEnv": "LOCAL_API_KEY",
                        "timeoutMs": int(request_timeout * 1000),
                        "maxRequestImages": 16,
                        "models": [
                            {
                                "id": DSH_MODEL,
                                "contextWindow": 1000000,
                                "input": ["text", "image"],
                                "reasoningEfforts": {
                                    "off": None,
                                    "low": "low",
                                    "high": "high",
                                    "max": "max",
                                },
                            }
                        ],
                    }
                }
            },
        },
        {
            "id": "tool-fs",
            "name": "@deepseek-ai/dsh-tool-fs",
            "config": {
                "read": True,
                "readImage": True,
                "write": True,
                "edit": False,
                "applyPatch": False,
            },
        },
        *[{"id": name, "disabled": True} for name in disabled],
        {"insert": [{"id": "value-evidence", "name": str(HERE / "robot_value.mjs")}]},
        {"id": "headless-runner", "inject": ["headlessStartup", "valueEvidence"]},
    ]


def _credential(credential_file=None):
    if key := os.getenv("LOCAL_API_KEY"):
        return key
    path = (
        Path(credential_file)
        if credential_file
        else Path.home() / ".dsh/.credentials.yaml"
    )
    if path.is_file() and (
        match := re.search(
            r"^\s+LOCAL_API_KEY:\s*(.+)$", path.read_text(), re.MULTILINE
        )
    ):
        return match[1].strip().strip("\"'")
    raise ValueError("DSH requires LOCAL_API_KEY or ~/.dsh/.credentials.yaml")
