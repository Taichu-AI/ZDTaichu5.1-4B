import importlib.util
import json
from pathlib import Path
import sys

import httpx

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base))
sys.path.insert(0, str(base.parents[1] / "scripts"))
spec = importlib.util.spec_from_file_location(
    "base_responses", base / "responses_transport.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_custom_model_env_key_and_native_tool_replay(tmp_path, monkeypatch):
    monkeypatch.setenv("BASE_TEST_SECRET", "secret-value")
    calls = []
    outputs = [
        dict(type="reasoning", id="r1", encrypted_content="opaque", summary=[]),
        dict(
            type="message",
            content=[
                dict(
                    type="output_text", text="Observation\nReady.\nReasoning\nMeasure."
                )
            ],
        ),
        dict(
            type="function_call",
            call_id="c1",
            name="python",
            arguments='{"code":"print(1)"}',
        ),
    ]

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return httpx.Response(
            200, json=dict(output=outputs, usage=dict(input_tokens=5, output_tokens=9))
        )

    transport = module.BaseResponsesTransport(
        tmp_path,
        dict(base_url="http://localhost/v1", api_key_env="BASE_TEST_SECRET"),
        "custom-small-model",
        post=post,
    )
    body = dict(
        messages=[dict(role="user", content="task")],
        tools=[
            dict(
                type="function",
                function=dict(name="python", parameters=dict(type="object")),
            )
        ],
        max_completion_tokens=200,
    )
    status, payload = transport("", body, 10)
    assert status == 200
    reply = payload["choices"][0]["message"]
    assert reply["tool_calls"][0]["function"]["name"] == "python"
    assert payload["usage"]["completion_tokens"] == 9
    body["messages"] += [reply, dict(role="tool", tool_call_id="c1", content="1")]
    transport("", body, 10)
    url, request = calls[-1]
    assert url == "http://localhost/v1/responses"
    assert request["json"]["model"] == "custom-small-model"
    assert request["json"]["input"][1:4] == outputs
    assert request["json"]["input"][-1]["type"] == "function_call_output"
    assert request["headers"]["Authorization"] == "Bearer secret-value"
    assert all(
        "secret-value" not in path.read_text() for path in tmp_path.glob("*.json")
    )


def test_responses_custom_auth_and_no_reasoning(tmp_path):
    seen = []

    def post(url, **kwargs):
        seen.append(kwargs)
        return httpx.Response(200, json=dict(output=[]))

    transport = module.BaseResponsesTransport(
        tmp_path,
        dict(
            base_url="http://local/v1/responses",
            api_key="test-key",
            api_key_header="api-key",
            responses_reasoning=False,
        ),
        "local",
        post=post,
    )
    assert transport("", dict(messages=[], tools=[]), 10)[0] == 200
    assert seen[0]["headers"] == {"api-key": "test-key"}
    assert "reasoning" not in seen[0]["json"]
