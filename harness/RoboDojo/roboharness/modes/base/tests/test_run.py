import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pyrualean.arms import ArmResult
from repair_rollout.contracts import Budget
from repair_rollout.engine import Model

spec = importlib.util.spec_from_file_location(
    "base_entry_under_test", Path(__file__).resolve().parents[1] / "run.py"
)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


@pytest.mark.parametrize("success", [True, False])
@pytest.mark.parametrize("template", ["original", "claude-public-v1"])
@pytest.mark.parametrize("empty_first", [False, True])
def test_base_uses_original_actor_only(
    tmp_path, monkeypatch, success, template, empty_first
):
    from repair_rollout import engine

    monkeypatch.setattr(
        engine, "diagnose", lambda *a, **k: pytest.fail("base must not judge")
    )
    monkeypatch.setattr(
        engine,
        "run_campaign",
        lambda *a, **k: pytest.fail("base must not use repair orchestration"),
    )
    seen = []

    class Transport:
        def __call__(self, url, body, timeout):
            seen.append(body)
            call = dict(
                id="one",
                type="function",
                function=dict(
                    name="complete", arguments=json.dumps(dict(summary="done"))
                ),
            )
            content = (
                ""
                if empty_first and len(seen) == 1
                else "Observation\nFeedback.\nReasoning\nFinish."
            )
            message = dict(role="assistant", content=content, tool_calls=[call])
            return 200, dict(choices=[dict(message=message)])

        def close(self):
            pass

    closed = []
    executed = []
    root = tmp_path / "actor"
    root.mkdir()
    session = SimpleNamespace(
        root=root,
        card=SimpleNamespace(render=lambda: "Task"),
        checkpoints=[dict(images={})],
        native=SimpleNamespace(episode_over=lambda: False),
        restore_receipt=dict(verified=True),
        kit=SimpleNamespace(
            _globals={"tools": SimpleNamespace(catalog=lambda: {})},
            get_tools_spec=lambda: [
                dict(name="complete", description="finish", input_schema={})
            ],
            execute_tool=lambda *a: (
                executed.append(a) or ArmResult(dict(completed=True))
            ),
        ),
        conclude=lambda: dict(
            native_success=success, native_verified=True, restore_verified=True
        ),
        close=lambda: closed.append(True),
    )
    count = 2 if empty_first else 1
    model = Model(
        lambda directory: Transport(),
        "small-model",
        Budget(actor_calls=count, total_model_calls=count),
        tmp_path / "model",
    )
    prompt = (
        base.actor_system_prompt("Actor rules", "API docs", template)
        if template != "original"
        else None
    )
    result = base.run_base(
        tmp_path, lambda directory: session, model, system_prompt=prompt
    )
    assert result["native_success"] is success and result["score_eligible"]
    assert result["model_calls"] == count and closed == [True] and len(executed) == 1
    assert len(seen) == count and {t["function"]["name"] for t in seen[0]["tools"]} == {
        "complete"
    }
    if prompt is not None:
        assert seen[0]["messages"][0]["content"] == prompt
        assert "CLAUDE-SPECIFIC" in prompt
        assert (
            seen[0]["messages"][1]["content"][0]["text"] == "Task\nAvailable tools:\n{}"
        )
    else:
        from repair_rollout.prompts import ACTOR, api_reference

        assert seen[0]["messages"][0]["content"] == ACTOR + "\n\n" + api_reference()
    assert not (tmp_path / "judge.json").exists()


def test_base_startup_fault_is_not_model_failure(tmp_path):
    def broken(_):
        raise RuntimeError("service unavailable")

    result = base.run_base(tmp_path, broken, SimpleNamespace(calls=0))
    assert result["status"] == "infrastructure_error"
    assert not result["score_eligible"] and result["native_success"] is None


def test_default_unlimited_phase_retains_actor_call_budget():
    args = base.parser().parse_args(
        [
            "--runtime",
            "r",
            "--machine-config",
            "m",
            "--model-config",
            "c",
            "--out",
            "o",
            "--model",
            "x",
            "--task",
            "t",
            "--layout",
            "0",
            "--gpu",
            "0",
        ]
    )
    assert args.phase_seconds == 0 and args.actor_calls == 100
    assert args.actor_template == "original"


def test_template_preserves_default_and_rejects_unknown():
    assert base.actor_system_prompt("actor", "api") == "actor\n\napi"
    with pytest.raises(ValueError, match="unknown Actor template"):
        base.actor_system_prompt("actor", "api", "unknown")


def test_fable_checklist_template_appends_after_original_prompt():
    import run

    prompt = run.actor_system_prompt("ACTOR", "API", "fable-checklist-v1")
    assert prompt.startswith("ACTOR\n\nAPI\n\n")
    assert "EXECUTION CHECKLIST — fable-checklist-v1" in prompt
    assert run.CONDITIONS["fable-checklist-v1"] == "base-fable-checklist-v1"
    assert run.OUTPUTS["fable-checklist-v1"] == "Observation/Reasoning/python(code)"
