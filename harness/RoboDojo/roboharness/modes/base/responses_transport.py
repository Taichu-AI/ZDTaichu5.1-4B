"""Generic Responses endpoint adapter; retain native assistant replay items."""

import copy

from lean_responses_transport import ResponsesTransport
from transport import BaseChatTransport


class BaseResponsesTransport(BaseChatTransport):
    # These helpers preserve native reasoning/function-call item replay. Endpoint,
    # authentication, model selection and logging belong to the independent base.
    native_input = ResponsesTransport.native_input

    def __init__(self, directory, config, model, reasoning_effort="low", post=None):
        super().__init__(directory, config, model, post=post)
        self.outputs = {}
        self.reasoning_effort = reasoning_effort

    def __call__(self, _url, chat, timeout):
        # Reuse Chat transport's exact-byte image archive, request cap, HTTP error
        # handling and credential redaction via its injected POST boundary.
        original_post = self.post

        def post(_endpoint, *, headers, json, timeout):
            body = dict(
                model=self.model,
                input=self.native_input(json["messages"]),
                tools=[
                    dict(type="function", strict=False, **tool["function"])
                    for tool in json.get("tools", [])
                ],
                tool_choice=json.get("tool_choice", "auto"),
                max_output_tokens=json["max_tokens"],
                store=False,
            )
            if isinstance(body["tool_choice"], dict):
                body["tool_choice"] = dict(
                    type="function", name=body["tool_choice"]["function"]["name"]
                )
            if self.config.get("responses_reasoning", True):
                body["reasoning"] = dict(effort=self.reasoning_effort)
                body["include"] = ["reasoning.encrypted_content"]
            for key in ("temperature", "top_p", "parallel_tool_calls"):
                if key in json:
                    body[key] = json[key]
            header_name = self.config.get("api_key_header", "Authorization")
            if self.key and header_name != "Authorization":
                headers = {header_name: self.key}
            endpoint = (
                self.base_url
                if self.base_url.endswith("/responses")
                else self.base_url + "/responses"
            )
            # Archive the actual Responses input too; images use content hashes.
            logged = copy.deepcopy(body)
            for item in logged["input"]:
                for part in item.get("content", []):
                    if isinstance(part, dict) and part.get("type") == "input_image":
                        part["image_url"] = (
                            "[Exact bytes archived in sibling images directory]"
                        )
            self._write(self.root / f"{self.count:03d}.native-request.json", logged)
            response = original_post(
                endpoint, headers=headers, json=body, timeout=timeout
            )
            return response

        self.post = post
        try:
            status, payload = super().__call__(_url, chat, timeout)
        finally:
            self.post = original_post
        if status != 200:
            return status, payload
        if payload.get("error") or not isinstance(payload.get("output"), list):
            return 502, {"error": {"message": "Invalid Responses output"}}
        outputs = payload["output"]
        self.outputs[len(chat["messages"])] = copy.deepcopy(outputs)
        text = "\n".join(
            part.get("text", "")
            for item in outputs
            if item.get("type") == "message"
            for part in item.get("content", [])
            if part.get("type") == "output_text"
        )
        calls = [
            dict(
                id=item["call_id"],
                type="function",
                function=dict(name=item["name"], arguments=item["arguments"]),
            )
            for item in outputs
            if item.get("type") == "function_call"
        ]
        message = dict(role="assistant", content=text or None)
        if calls:
            message["tool_calls"] = calls
        usage = payload.get("usage") or {}
        return 200, dict(
            choices=[
                dict(message=message, finish_reason="tool_calls" if calls else "stop")
            ],
            usage=dict(
                prompt_tokens=usage.get("input_tokens", 0),
                completion_tokens=usage.get("output_tokens", 0),
                prompt_tokens_details=usage.get("input_tokens_details", {}),
                completion_tokens_details=usage.get("output_tokens_details", {}),
            ),
        )
