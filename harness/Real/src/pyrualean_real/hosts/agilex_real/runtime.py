"""AgileX request formatting and console output for the shared OpenAI runtime."""
import json
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import build_opener, ProxyHandler, Request, HTTPRedirectHandler
from urllib.error import HTTPError

URL = "http://127.0.0.1:18057/v1/chat/completions"


class LocalOnly(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def options(backend, base_url, supplied=None):
    """Keep the local training request format inside the shared agent loop."""
    result = dict(supplied or {})
    if base_url and base_url.rstrip("/") in (URL, URL.removesuffix("/chat/completions")):
        result.setdefault("transport", lambda url, body, timeout: transport(
            url, body, timeout, backend.log, backend.args.out))
        extra = dict(top_p=1., top_k=-1, repetition_penalty=1.)
        extra.update(result.get("extra_body") or {})
        result["extra_body"] = extra
    return result


def training_request(body):
    # The exported rollout has two user turns before the first assistant.
    messages = [dict(role="user", content="Complete the robot task using the tools.")]
    for m in body["messages"]:
        content = m["content"]
        if m["role"] == "tool":
            try:
                content = json.dumps(json.loads(content), ensure_ascii=False)
            except ValueError:
                pass
        elif m["role"] == "user" and len(messages) > 1 and isinstance(content, list):
            content = [dict(type="text", text="Images returned by the robot tools.")] + [
                p for p in content if p["type"] == "image_url"]
        messages.append(dict(m, content=content))
    tools = [dict(t, function=dict(t["function"], strict=False)) for t in body["tools"]]
    return dict(body, messages=messages, tools=tools)


def display_content(content):
    """Render text and tool results without dumping camera image payloads."""
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                source = part.get("image_url")
                url = source.get("url") if isinstance(source, dict) else source
                if isinstance(url, str) and url.startswith("data:image/") and ";" in url[:64]:
                    print(f"[图片 {url[:64].split(';', 1)[0][5:]}]")
                else:
                    print("[图片]")
            elif isinstance(part, dict) and "text" in part:
                print(part["text"])
            else:
                print(part)
    elif content:
        print(content)


def display_request(body, attempt):
    messages = body["messages"]
    history = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    turn = len(history) + 1
    print(f"\n===== 第 {turn} 轮 · 模型输入 · {body['model']} =====")
    if not history:
        print("[工具定义]", json.dumps(body["tools"], ensure_ascii=False, indent=2))
    else:
        print(f"[请求共 {len(messages)} 条消息，以下仅显示新增输入]")
    if attempt > 1 and history:
        print("[重试时修改的首条消息]", messages[0]["content"])
    for m in messages[history[-1]+1 if history else 0:]:
        print(f"[{m['role']}]")
        content = m.get("content")
        if m["role"] == "tool" and isinstance(content, str):
            try:
                content = json.dumps(json.loads(content), ensure_ascii=False, indent=2)
            except ValueError:
                pass
        display_content(content)
    sys.stdout.flush()
    return turn


def display_response(turn, message, reason):
    print(f"\n===== 第 {turn} 轮 · 模型输出 · {reason} =====")
    # Only display fields actually returned by the local vLLM endpoint.
    thinking = message.get("reasoning_content") or message.get("reasoning")
    if thinking:
        print("[think]", thinking, sep="\n")
    display_content(message.get("content"))
    if message.get("refusal"):
        print(message["refusal"])
    for call in message.get("tool_calls") or []:
        function = call.get("function", {})
        print(f"[工具调用 {function.get('name', '')}]")
        args = function.get("arguments", "")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                pass
        if function.get("name") == "python" and isinstance(args, dict) and set(args) == {"code"}:
            print(args["code"])
        else:
            print(args if isinstance(args, str) else json.dumps(args, ensure_ascii=False, indent=2))
    if reason == "length":
        print("[输出被截断，本次工具调用已丢弃]")
    sys.stdout.flush()


def transport(url, body, timeout, log, out):
    if url != URL:
        raise ValueError("unexpected vLLM URL")
    body = training_request(body)
    start = time.monotonic()
    if len(body["messages"]) == 2:
        (out/"request.json").write_text(json.dumps(body, ensure_ascii=False))
    for attempt in (1, 2):
        turn = display_request(body, attempt)
        left = timeout - (time.monotonic()-start)
        if left <= 0:
            return 408, "vLLM request budget expired"
        log("request", model=body["model"], temperature=body["temperature"], timeout_s=left,
            messages=len(body["messages"]), url=url, attempt=attempt)
        req = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        sent = time.monotonic()
        try:
            with build_opener(ProxyHandler({}), LocalOnly()).open(req, timeout=left) as stream:
                result = json.load(stream)
        except HTTPError as exc:
            text = exc.read(500).decode(errors="replace")
            print(f"[模型请求失败 HTTP {exc.code}] {text}", flush=True)
            return exc.code, text
        choice = result["choices"][0]
        reason = choice["finish_reason"]
        message = choice["message"] or {}
        log("response", seconds=round(time.monotonic()-sent, 3), usage=result.get("usage"),
            finish_reason=reason, attempt=attempt,
            calls=message.get("tool_calls") if reason in ("stop", "tool_calls") else None)
        display_response(turn, message, reason)
        if reason != "length":
            if reason not in ("stop", "tool_calls") or not message or message.get("refusal"):
                raise ValueError("incomplete or refused response")
            return 200, result

        # Keep partial responses out of both the tool loop and the next prompt.
        with NamedTemporaryFile("w", dir=out, prefix="truncated-", suffix=".json",
                                delete=False, encoding="utf-8") as archive:
            json.dump(result, archive, ensure_ascii=False)
        retry = attempt == 1 and not message.get("refusal")
        log("output_limit", archive=Path(archive.name).name, retry=retry)
        if not retry:
            return 422, "output_limit: truncated response discarded"
        # A new user turn would drop history in the deployed chat template.
        body["messages"][0]["content"] += " Be concise. Return one complete tool call."

