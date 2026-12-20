import base64
import importlib.util
import json
from pathlib import Path

import httpx
import pytest

spec = importlib.util.spec_from_file_location(
    "base_transport", Path(__file__).parents[1] / "transport.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
BaseChatTransport = module.BaseChatTransport


def test_sampling_tools_and_no_implicit_thinking(tmp_path):
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return httpx.Response(200, json={"choices": [], "usage": {"total_tokens": 17}})

    transport = BaseChatTransport(
        tmp_path,
        dict(
            base_url="http://localhost/v1",
            sampling={
                "temperature": 0.2,
                "top_p": 0.9,
                "max_tokens": 100,
                "model": "wrong",
                "messages": [],
            },
        ),
        "trained",
        post=post,
    )
    body = dict(
        model="other",
        messages=[{"role": "user", "content": "hello"}],
        tools=[{"type": "function"}],
        tool_choice="required",
        reasoning_effort="low",
        max_completion_tokens=8192,
    )
    status, _ = transport("ignored", body, 1000)
    url, call = calls[0]
    assert status == 200 and url == "http://localhost/v1/chat/completions"
    assert call["timeout"] == 180 and call["headers"] == {}
    assert (
        call["json"]["model"] == "trained"
        and call["json"]["messages"] == body["messages"]
    )
    assert (
        call["json"]["tools"] == body["tools"]
        and call["json"]["tool_choice"] == "required"
    )
    assert call["json"]["max_tokens"] == 100 and "enable_thinking" not in call["json"]
    assert "reasoning_effort" not in call["json"] and body["model"] == "other"
    meta = json.loads((tmp_path / "001.meta.json").read_text())
    assert meta["role"] == "actor" and meta["usage"]["total_tokens"] == 17


def test_explicit_template_and_image_cap_preserve_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_MODEL_KEY", "test-secret")
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs)
        return httpx.Response(200, json={"choices": []})

    raw = b"unchanged image bytes"
    image = "data:image/png;base64," + base64.b64encode(raw).decode()
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    dict(type="image_url", image_url={"url": image}) for _ in range(52)
                ],
            }
        ]
    }
    transport = BaseChatTransport(
        tmp_path,
        dict(
            base_url="http://localhost/v1",
            api_key_env="TEST_MODEL_KEY",
            chat_template_kwargs={"enable_thinking": False},
        ),
        "trained",
        post=post,
    )
    transport("", body, 10)
    sent = calls[0]["json"]
    assert sent["tool_choice"] == "auto"
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["messages"][0]["content"][0]["type"] == "text"
    assert sum(p["type"] == "image_url" for p in sent["messages"][0]["content"]) == 50
    assert next((tmp_path / "images").iterdir()).read_bytes() == raw
    assert calls[0]["headers"]["Authorization"] == "Bearer test-secret"
    assert all("test-secret" not in p.read_text() for p in tmp_path.glob("*.json"))
    assert len(json.loads((tmp_path / "001.images.json").read_text())) == 52


def test_http_and_transport_errors_do_not_expose_credentials(tmp_path):
    config = dict(base_url="http://localhost/v1", api_key="test-secret")
    transport = BaseChatTransport(
        tmp_path,
        config,
        "trained",
        post=lambda *a, **kw: httpx.Response(
            401, json={"error": "test-secret and provider details"}
        ),
    )
    status, payload = transport("", {"messages": []}, 10)
    assert status == 401 and payload == {"error": {"message": "Model HTTP status 401"}}

    def timeout(*args, **kwargs):
        raise httpx.ReadTimeout("test-secret")

    transport.post = timeout
    with pytest.raises(TimeoutError, match="Model request timed out"):
        transport("", {"messages": []}, 10)
    assert all("test-secret" not in p.read_text() for p in tmp_path.glob("*.json"))


def test_invalid_response_and_missing_key(tmp_path):
    transport = BaseChatTransport(
        tmp_path,
        {"base_url": "http://localhost/v1"},
        "trained",
        post=lambda *a, **kw: httpx.Response(200, text="not JSON"),
    )
    assert transport("", {"messages": []}, 10)[0] == 502
    with pytest.raises(ValueError, match="environment variable"):
        BaseChatTransport(
            tmp_path,
            {"base_url": "http://localhost/v1", "api_key_env": "NONEXISTENT_TEST_KEY"},
            "x",
        )


def test_real_http_round_trip_without_gpu(tmp_path):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            seen.append(
                (
                    self.path,
                    json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                )
            )
            payload = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Observation\nReady\nReasoning\nFinish",
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "type": "function",
                                        "function": {
                                            "name": "complete",
                                            "arguments": '{"summary":"done"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    transport = BaseChatTransport(
        tmp_path, {"base_url": f"http://127.0.0.1:{server.server_port}/v1"}, "trained"
    )
    try:
        status, payload = transport(
            "", dict(messages=[dict(role="user", content="task")], tools=[]), 10
        )
        assert (
            status == 200
            and payload["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
            == "complete"
        )
        assert seen[0][0] == "/v1/chat/completions" and seen[0][1]["model"] == "trained"
    finally:
        transport.close()
        server.shutdown()
        server.server_close()
        thread.join()


def test_explicit_proxy_is_validated_and_env_proxy_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://should-not-be-used:1")
    with pytest.raises(ValueError, match="proxy"):
        BaseChatTransport(
            tmp_path / "a", dict(base_url="https://x/v1", proxy="ftp://bad"), "m"
        )
    t = BaseChatTransport(
        tmp_path / "b", dict(base_url="https://x/v1", proxy="http://10.0.0.4:8080"), "m"
    )
    assert (
        t.client._transport is not None and t.client._mounts
    )  # explicit proxy mounted
    t.close()
    t = BaseChatTransport(tmp_path / "c", dict(base_url="https://x/v1"), "m")
    assert not t.client._mounts  # no env proxy inherited
    t.close()
