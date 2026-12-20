"""Three-field Actor protocol for the base harness (``--actor-template three-field-v1``).

The model sees ``python(observation, reasoning, code)`` and
``complete(observation, reasoning, summary)`` with every field required, so the
public explanation travels in tool arguments instead of the reply body.  The
recovery engine is unchanged: replies are translated to its own form (body
``Observation: ...`` / ``Reasoning: ...`` plus ``python(code)`` or
``complete(summary)``) and requests are translated back, replaying each earlier
model reply exactly as the model sent it.  Nothing is written on the model's
behalf: a reply with a missing or empty field reaches the engine with an empty
body and is rejected there, without executing.
"""

import copy
import json
from pathlib import Path

TEMPLATES = {
    name: Path(__file__).parent / f"templates/{name}.txt"
    for name in ("three-field-v1", "three-field-v2")
}
TEMPLATE = TEMPLATES["three-field-v1"]

#: Lines of the recovery ACTOR prompt that prescribe the reply-body format.  They
#: are replaced by the template; every other ACTOR rule is kept verbatim.
ACTOR_BODY_FORMAT = (
    "You control a robot through persistent Python cells.\n"
    "Each reply contains Observation and Reasoning headings in the public reply body.\n"
    "Observation: state what the current observations and execution feedback establish.\n"
    "Reasoning: briefly explain the chosen next action and its basis.\n"
    "The accompanying python(code) tool call is Action. Do not duplicate code in prose.\n"
)
ACTOR_COMPLETE = "Use complete(summary) when finished or unable to continue. "

ENGINE_REJECT_TOOL = "Not executed: provide Observation and Reasoning in the reply body, and exactly one available tool call."
ENGINE_REJECT_USER = "Use Observation / Reasoning and one tool call in this reply."
REJECT_TOOL = (
    "Not executed: python requires non-empty observation, reasoning and code strings "
    "(complete: observation, reasoning and summary), and exactly one available tool call."
)
REJECT_USER = "Call exactly one tool with non-empty observation, reasoning and code (or summary) arguments."

_PUBLIC = dict(
    observation=dict(
        type="string",
        description="Facts established by the current images and execution feedback; state uncertainty explicitly.",
    ),
    reasoning=dict(
        type="string",
        description="Basis for the next step, consistent with observation and code.",
    ),
)
PAYLOAD = dict(python="code", complete="summary")
SCHEMAS = dict(
    python=dict(
        type="object",
        properties=dict(
            _PUBLIC,
            code=dict(
                type="string",
                description="Executable Python only; the only field that is executed.",
            ),
        ),
        required=["observation", "reasoning", "code"],
        additionalProperties=False,
    ),
    complete=dict(
        type="object",
        properties=dict(
            _PUBLIC,
            summary=dict(
                type="string",
                description="Claimed outcome; native evaluation decides success.",
            ),
        ),
        required=["observation", "reasoning", "summary"],
        additionalProperties=False,
    ),
)


def actor_rules(actor):
    """ACTOR without its reply-body format lines (they must appear exactly once)."""
    for old in (ACTOR_BODY_FORMAT, ACTOR_COMPLETE):
        if actor.count(old) != 1:
            raise RuntimeError(
                f"recovery ACTOR prompt drifted: {old[:50]!r} found {actor.count(old)} times"
            )
        actor = actor.replace(old, "")
    return actor


def system_prompt(actor, api, template="three-field-v1"):
    return TEMPLATES[template].read_text() + "\n" + actor_rules(actor) + "\n\n" + api


def public_fields(name, arguments):
    """``(observation, reasoning, payload)`` when a three-field call is complete, else ``None``."""
    key = PAYLOAD.get(name)
    try:
        args = json.loads(arguments)
    except (TypeError, ValueError):
        return None
    if (
        key is None
        or not isinstance(args, dict)
        or set(args) != {"observation", "reasoning", key}
    ):
        return None
    if not all(isinstance(args[k], str) and args[k].strip() for k in args):
        return None
    return args["observation"].strip(), args["reasoning"].strip(), args[key]


class ThreeFieldTransport:
    """Wrap a Chat Completions transport; the engine keeps its original protocol."""

    def __init__(self, inner):
        self.inner = inner
        self.wire = {}  # first tool_call id -> the assistant message exactly as the model sent it

    def __getattr__(self, name):
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)

    def __setattr__(self, name, value):
        if name == "rollout_phase" and "inner" in self.__dict__:
            setattr(self.inner, name, value)
        object.__setattr__(self, name, value)

    def close(self):
        self.inner.close()

    def _request(self, body):
        body = copy.deepcopy(body)
        for tool in body.get("tools", []):
            fn = tool.get("function", {})
            if fn.get("name") in SCHEMAS:
                fn["parameters"] = copy.deepcopy(SCHEMAS[fn["name"]])
        for index, message in enumerate(body.get("messages", [])):
            calls = message.get("tool_calls") or []
            if (
                message.get("role") == "assistant"
                and calls
                and calls[0].get("id") in self.wire
            ):
                body["messages"][index] = copy.deepcopy(self.wire[calls[0]["id"]])
            elif (
                message.get("role") == "tool"
                and message.get("content") == ENGINE_REJECT_TOOL
            ):
                message["content"] = REJECT_TOOL
            elif (
                message.get("role") == "user"
                and message.get("content") == ENGINE_REJECT_USER
            ):
                message["content"] = REJECT_USER
        return body

    def _reply(self, message):
        calls = message.get("tool_calls") or []
        if not calls:
            return message
        self.wire[calls[0]["id"]] = copy.deepcopy(message)
        engine = copy.deepcopy(message)
        fields = (
            public_fields(
                calls[0]["function"].get("name"), calls[0]["function"].get("arguments")
            )
            if len(calls) == 1
            else None
        )
        if fields is None:
            # The engine rejects an empty body before reading arguments.
            engine["content"] = ""
            return engine
        observation, reasoning, payload = fields
        name = calls[0]["function"]["name"]
        engine["content"] = f"Observation: {observation}\nReasoning: {reasoning}"
        engine["tool_calls"][0]["function"]["arguments"] = json.dumps(
            {PAYLOAD[name]: payload}, ensure_ascii=False
        )
        return engine

    def __call__(self, url, body, timeout):
        # Provider retries live in retry.RetryingTransport (wrapped below this layer).
        status, payload = self.inner(url, self._request(body), timeout)
        if status == 200 and isinstance(payload, dict) and payload.get("choices"):
            payload = copy.deepcopy(payload)
            choice = payload["choices"][0]
            if isinstance(choice.get("message"), dict):
                choice["message"] = self._reply(choice["message"])
        return status, payload
