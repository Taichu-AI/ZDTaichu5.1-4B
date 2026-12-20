import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pyrualean.arms import ArmResult
from repair_rollout.contracts import Budget
from repair_rollout.engine import Model

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import three_field  # noqa: E402
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("base_entry_three_field", BASE / "run.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def call(id, name, **args):
    return dict(
        id=id, type="function", function=dict(name=name, arguments=json.dumps(args))
    )


class Scripted:
    """Chat transport stub replying with scripted assistant messages; records requests."""

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, url, body, timeout):
        self.seen.append(json.loads(json.dumps(body)))
        message = self.replies.pop(0)
        return 200, dict(choices=[dict(message=dict(role="assistant", **message))])

    def close(self):
        pass


def session_for(tmp_path, executed):
    root = tmp_path / "actor"
    root.mkdir()
    specs = [
        dict(
            name="python",
            description="run",
            input_schema=dict(type="object", properties=dict(code=dict(type="string"))),
        ),
        dict(
            name="complete",
            description="finish",
            input_schema=dict(
                type="object", properties=dict(summary=dict(type="string"))
            ),
        ),
    ]

    def execute(name, args):
        executed.append((name, args))
        return ArmResult(
            dict(completed=True)
            if name == "complete"
            else dict(stdout="ok", native_step=0)
        )

    return SimpleNamespace(
        root=root,
        card=SimpleNamespace(render=lambda: "Task"),
        checkpoints=[dict(images={})],
        native=SimpleNamespace(episode_over=lambda: False),
        restore_receipt=dict(verified=True),
        kit=SimpleNamespace(
            _globals={"tools": SimpleNamespace(catalog=lambda: {})},
            get_tools_spec=lambda: specs,
            execute_tool=execute,
        ),
        capture_checkpoint=lambda: dict(native_step=0, images={}),
        conclude=lambda: dict(
            native_success=False, native_verified=True, restore_verified=True
        ),
        close=lambda: None,
    )


def test_prompt_replaces_body_format_and_keeps_actor_rules():
    from repair_rollout.prompts import ACTOR

    prompt = base.actor_system_prompt(ACTOR, "API docs", "three-field-v1")
    assert prompt.startswith(three_field.TEMPLATE.read_text())
    assert "reply body" not in prompt.split("API docs")[0].replace("回复正文", "")
    assert "Native evaluation\ndetermines task success." in prompt and prompt.endswith(
        "\n\nAPI docs"
    )
    with pytest.raises(RuntimeError, match="drifted"):
        three_field.actor_rules("something else")


def test_public_fields_require_all_nonempty_strings():
    ok = json.dumps(dict(observation="o", reasoning="r", code="x=1"))
    assert three_field.public_fields("python", ok) == ("o", "r", "x=1")
    for bad in (
        dict(code="x=1"),
        dict(observation="", reasoning="r", code="x=1"),
        dict(observation="o", reasoning="r", code="x", extra=1),
        dict(observation="o", reasoning=3, code="x"),
    ):
        assert three_field.public_fields("python", json.dumps(bad)) is None
    assert three_field.public_fields("python", "not json") is None
    assert three_field.public_fields(
        "complete", json.dumps(dict(observation="o", reasoning="r", summary="s"))
    ) == ("o", "r", "s")
    assert three_field.public_fields("other", ok) is None


def test_rollout_executes_only_complete_three_field_calls(tmp_path):
    executed = []
    session = session_for(tmp_path, executed)
    stub = Scripted(
        [
            dict(content="", tool_calls=[call("a", "python", code="bad()")]),
            dict(
                content="",
                tool_calls=[
                    call(
                        "b",
                        "python",
                        observation="Nothing ran yet.",
                        reasoning="Measure first.",
                        code="x = 1",
                    )
                ],
            ),
            dict(
                content=None,
                tool_calls=[
                    call(
                        "c",
                        "complete",
                        observation="Done.",
                        reasoning="Stop.",
                        summary="finished",
                    )
                ],
            ),
        ]
    )
    wrapped = []
    model = Model(
        lambda d: wrapped.append(three_field.ThreeFieldTransport(stub)) or wrapped[-1],
        "claude",
        Budget(actor_calls=3, total_model_calls=3),
        tmp_path / "model",
    )
    prompt = base.actor_system_prompt(
        "x\n" + three_field.ACTOR_BODY_FORMAT + three_field.ACTOR_COMPLETE,
        "API",
        "three-field-v1",
    )
    result = base.run_base(tmp_path, lambda d: session, model, system_prompt=prompt)

    assert executed == [
        ("python", {"code": "x = 1"}),
        ("complete", {"summary": "finished"}),
    ]
    assert result["model_calls"] == 3 and result["score_eligible"]
    first = stub.seen[0]
    python = next(t for t in first["tools"] if t["function"]["name"] == "python")[
        "function"
    ]["parameters"]
    assert (
        python["required"] == ["observation", "reasoning", "code"]
        and python["additionalProperties"] is False
    )
    assert first["messages"][0]["content"] == prompt
    # Second request: the rejected reply is replayed exactly as sent, with three-field rejection text.
    history = stub.seen[1]["messages"]
    assert history[-3]["tool_calls"][0]["function"]["arguments"] == json.dumps(
        dict(code="bad()")
    )
    assert (
        history[-2]["content"] == three_field.REJECT_TOOL
        and history[-1]["content"] == three_field.REJECT_USER
    )
    # Third request: the accepted reply is replayed with its original three arguments, not the engine form.
    replayed = stub.seen[2]["messages"][-2]
    assert (
        json.loads(replayed["tool_calls"][0]["function"]["arguments"])["observation"]
        == "Nothing ran yet."
    )
    assert replayed["content"] == ""
    trajectory = json.loads((session.root / "trajectory.json").read_text())
    assert any(
        m.get("content") == "Observation: Nothing ran yet.\nReasoning: Measure first."
        for m in trajectory["messages"]
    )


def test_cli_accepts_three_field_with_either_protocol():
    common = [
        "--runtime",
        "r",
        "--machine-config",
        "m",
        "--model-config",
        "c",
        "--model",
        "x",
        "--task",
        "t",
        "--layout",
        "0",
        "--gpu",
        "0",
        "--actor-template",
        "three-field-v2",
        "--out",
        "o",
    ]
    for protocol in ("chat_completions", "responses"):
        args = base.parser().parse_args(common + ["--api-protocol", protocol])
        assert args.actor_template == "three-field-v2" and args.api_protocol == protocol
    assert base.CONDITIONS["three-field-v1"] == "base-three-field-v1"


def test_three_field_over_responses_replays_native_items(tmp_path):
    sys.path.insert(0, str(BASE.parents[1] / "scripts"))
    from responses_transport import BaseResponsesTransport

    sent = []

    class Reply:
        status_code = 200

        def __init__(self, body):
            self.body = body

        def json(self):
            return self.body

    def post(endpoint, headers, json, timeout):
        sent.append((endpoint, json))
        n = len(sent)
        args = dict(observation=f"obs {n}", reasoning=f"why {n}", code=f"x = {n}")
        return Reply(
            dict(
                output=[
                    dict(
                        type="reasoning", id=f"rs{n}", encrypted_content="E", summary=[]
                    ),
                    dict(
                        type="function_call",
                        call_id=f"c{n}",
                        name="python",
                        arguments=__import__("json").dumps(args),
                    ),
                ],
                usage=dict(input_tokens=1, output_tokens=1),
            )
        )

    inner = BaseResponsesTransport(
        tmp_path, dict(base_url="https://x/v1"), "GPT-6-astra", "low", post=post
    )
    t = three_field.ThreeFieldTransport(inner)
    tools = [
        dict(
            type="function",
            function=dict(
                name="python",
                description="d",
                parameters=dict(
                    type="object", properties=dict(code=dict(type="string"))
                ),
            ),
        ),
        dict(
            type="function",
            function=dict(
                name="complete",
                description="d",
                parameters=dict(
                    type="object", properties=dict(summary=dict(type="string"))
                ),
            ),
        ),
    ]
    messages = [dict(role="system", content="S"), dict(role="user", content="Task")]
    status, payload = t("u", dict(messages=messages, tools=tools, max_tokens=100), 10)
    reply = payload["choices"][0]["message"]
    assert status == 200 and reply["content"] == "Observation: obs 1\nReasoning: why 1"
    assert __import__("json").loads(
        reply["tool_calls"][0]["function"]["arguments"]
    ) == dict(code="x = 1")
    endpoint, body = sent[0]
    assert endpoint == "https://x/v1/responses" and body["model"] == "GPT-6-astra"
    python = next(x for x in body["tools"] if x["name"] == "python")
    assert python["parameters"]["required"] == ["observation", "reasoning", "code"]
    messages += [
        reply,
        dict(role="tool", tool_call_id="c1", content='{"stdout": "ok"}'),
    ]
    t("u", dict(messages=messages, tools=tools, max_tokens=100), 10)
    replay = sent[1][1]["input"]
    assert [i.get("type") for i in replay[-3:]] == [
        "reasoning",
        "function_call",
        "function_call_output",
    ]
    assert __import__("json").loads(replay[-2]["arguments"])["observation"] == "obs 1"


def test_provider_400_429_5xx_are_retried_twice_for_any_protocol():
    from retry import RetryingTransport

    ok = (
        200,
        dict(
            choices=[
                dict(
                    message=dict(
                        role="assistant",
                        content="Observation: o\nReasoning: r",
                        tool_calls=[call("z", "python", code="x=1")],
                    )
                )
            ]
        ),
    )
    replies, seen, waits = [(400, {}), (502, {}), ok], [], []
    t = RetryingTransport(
        lambda u, b, s: (seen.append(b), replies.pop(0))[1], sleep=waits.append
    )
    status, payload = t("u", dict(messages=[]), 10)
    assert status == 200 and len(seen) == 3 and waits == [15.0, 30.0] and t.retries == 2
    assert (
        RetryingTransport(lambda *a: (503, {}), sleep=lambda s: None)("u", {}, 1)[0]
        == 503
    )
    assert (
        RetryingTransport(
            lambda *a: (401, {}), sleep=lambda s: pytest.fail("401 is not retried")
        )("u", {}, 1)[0]
        == 401
    )
    # Three-field translation still applies on top of a retried request.
    replies[:] = [
        (500, {}),
        (
            200,
            dict(
                choices=[
                    dict(
                        message=dict(
                            role="assistant",
                            content="",
                            tool_calls=[
                                call(
                                    "y",
                                    "python",
                                    observation="o",
                                    reasoning="r",
                                    code="x=2",
                                )
                            ],
                        )
                    )
                ]
            ),
        ),
    ]
    tf = three_field.ThreeFieldTransport(
        RetryingTransport(lambda u, b, s: replies.pop(0), sleep=lambda s: None)
    )
    assert (
        tf("u", dict(messages=[], tools=[]), 1)[1]["choices"][0]["message"]["content"]
        == "Observation: o\nReasoning: r"
    )


def test_filtered_empty_reply_is_rejected_not_infrastructure():
    t = three_field.ThreeFieldTransport(
        lambda *a: (
            200,
            dict(
                choices=[
                    dict(
                        finish_reason="content_filter",
                        message=dict(role="assistant", content=""),
                    )
                ]
            ),
        )
    )
    status, payload = t("u", dict(messages=[], tools=[]), 10)
    assert status == 200 and payload["choices"][0]["message"] == dict(
        role="assistant", content=""
    )


def test_english_v2_template_is_selectable_and_separate():
    from repair_rollout.prompts import ACTOR

    prompt = base.actor_system_prompt(ACTOR, "API docs", "three-field-v2")
    assert prompt.startswith(three_field.TEMPLATES["three-field-v2"].read_text())
    assert "in English" in prompt and "回复" not in prompt
    assert base.CONDITIONS["three-field-v2"] == "base-three-field-v2"
    assert base.actor_system_prompt(ACTOR, "API docs", "three-field-v1").startswith(
        "你通过 Python"
    )
