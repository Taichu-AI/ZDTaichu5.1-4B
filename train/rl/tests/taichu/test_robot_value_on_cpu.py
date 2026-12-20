"""Contract tests for the event-level value reviewer.

These lock the rules that make the review usable for advantage attribution.
Each case below is a failure mode observed in the probe study, so a regression
here means the critic would again produce values the trainer cannot use.
"""

import asyncio
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from examples.taichu.libero.robot_value import curve_diagnostics, validate


def test_review_explicitly_disables_thinking_and_keeps_evidence_tools():
    from examples.taichu.libero.robot_critic import PLUGIN_FILE, patch_config

    patches = patch_config("http://local/v1/", "off", 123)
    provider = next(p for p in patches if p.get("id") == "llm-pi-ai")["config"][
        "providers"
    ]["local"]
    assert provider["api"] == "openai-responses"
    assert provider["models"][0]["reasoningEfforts"]["off"] == "none"
    assert provider["baseURL"] == "http://local/v1"
    assert provider["timeoutMs"] == 123000
    assert (
        next(p for p in patches if p.get("id") == "agent-default-model")["config"][
            "reasoningEffort"
        ]
        == "off"
    )
    tools = next(p for p in patches if p.get("id") == "tool-fs")["config"]
    assert tools["read"] and tools["readImage"]
    assert not any(tools[key] for key in ("write", "edit", "applyPatch"))
    assert next(p for p in patches if p.get("insert"))["insert"] == [
        {"id": "value-evidence", "name": str(PLUGIN_FILE)}
    ]
    assert patches[-1] == {
        "id": "headless-runner",
        "inject": ["headlessStartup", "valueEvidence"],
    }


def test_value_review_routes_by_generic_session_header():
    from examples.taichu.libero.robot_critic import patch_config

    patches = patch_config("http://lb/v1", "off", 300, session_id="run-a:episode-1")
    provider = next(p for p in patches if p.get("id") == "llm-pi-ai")["config"][
        "providers"
    ]["local"]
    assert provider["headers"] == {"X-Session-ID": "run-a:episode-1"}
    assert provider["api"] == "openai-responses"
    assert provider["models"][0]["reasoningEfforts"]["off"] == "none"


def review(values, events=None, retained=None, milestones=None, frames=None):
    n = len(values)
    events = events or ["observe"] * n
    retained = retained or [[] for _ in range(n)]
    return {
        "episode_id": "ep1",
        "milestones": milestones
        if milestones is not None
        else [
            {"id": "M1", "description": "object held"},
            {"id": "M2", "description": "object placed"},
        ],
        "turns": [
            {
                "turn": i + 1,
                "value": values[i],
                "event": events[i],
                "retained": retained[i],
                "evidence": "measured state",
            }
            for i in range(n)
        ],
        "frames": frames or [],
    }


def test_accepts_a_clean_review():
    # Values may only rise on a turn whose event did something physical.
    parsed = validate(
        review(
            [0.3, 0.3, 0.6, 0.99],
            events=["observe", "observe", "grasp", "place"],
            retained=[[], [], ["M1"], ["M2"]],
        ),
        "ep1",
        4,
        set(),
    )
    assert parsed["values"] == [0.3, 0.3, 0.6, 0.99]
    assert parsed["events"] == ["observe", "observe", "grasp", "place"]


def test_rejects_a_turn_that_observed_but_gained_value():
    # An idle turn claiming progress was the v1 failure mode.
    with pytest.raises(ValueError, match="observed but raised"):
        validate(review([0.3, 0.5]), "ep1", 2, set())


def test_allows_an_observed_drop_only_with_budget_pressure():
    result = review([0.5, 0.2])
    with pytest.raises(ValueError, match="without budget_pressure"):
        validate(result, "ep1", 2, set())
    result["turns"][1]["budget_pressure"] = True
    assert validate(result, "ep1", 2, set())["values"] == [0.5, 0.2]


def test_rejects_a_wasted_turn_that_gained_value():
    with pytest.raises(ValueError, match="wasted a call but raised"):
        validate(review([0.3, 0.6], events=["waste", "waste"]), "ep1", 2, set())


def test_rejects_losing_a_milestone_without_a_losing_event():
    with pytest.raises(ValueError, match="without a losing event"):
        validate(
            review([0.6, 0.6], events=["grasp", "observe"], retained=[["M1"], []]),
            "ep1",
            2,
            set(),
        )


@pytest.mark.parametrize("losing", ["drop", "regress", "grasp_failed", "place"])
def test_allows_milestone_loss_on_a_losing_event(losing):
    # `place` is included: releasing a held object at the destination ends
    # "object is held" as a success, not a loss.
    parsed = validate(
        review([0.6, 0.99], events=["grasp", losing], retained=[["M1"], ["M2"]]),
        "ep1",
        2,
        set(),
    )
    assert parsed["retained"][1] == ["M2"]


def test_rejects_unknown_event_and_unknown_milestone():
    with pytest.raises(ValueError, match="unknown event"):
        validate(review([0.3], events=["teleport"]), "ep1", 1, set())
    with pytest.raises(ValueError, match="unknown milestones"):
        validate(review([0.3], retained=[["M9"]]), "ep1", 1, set())


def test_rejects_wrong_turn_set_and_wrong_episode():
    with pytest.raises(ValueError, match="turns must be"):
        validate(review([0.3, 0.3]), "ep1", 3, set())
    with pytest.raises(ValueError, match="wrong episode"):
        validate(review([0.3]), "ep2", 1, set())


def test_rejects_citing_a_frame_that_was_never_opened():
    with pytest.raises(ValueError, match="never opened"):
        validate(review([0.3], frames=["data/images/x.jpg"]), "ep1", 1, set())


def test_rejects_out_of_range_values():
    with pytest.raises(ValueError, match="finite value in"):
        validate(review([1.5]), "ep1", 1, set())


def test_requires_a_milestone_ledger():
    with pytest.raises(ValueError, match="milestones must be"):
        validate(review([0.3], milestones=[]), "ep1", 1, set())


def test_curve_diagnostics_flag_a_step_like_curve():
    # Flat then a jump on the last turn: all advantage lands on one turn.
    flat = curve_diagnostics([0.3, 0.3, 0.3, 0.99])
    assert flat["step_like"] is True
    structured = curve_diagnostics([0.3, 0.6, 0.8, 0.99])
    assert structured["step_like"] is False


@pytest.mark.parametrize(
    "violation",
    [
        "observe_increase",
        "observe_drop",
        "waste_increase",
        "milestone_loss",
        "wrong_episode",
        "missing_turn",
        "unknown_milestone",
        "unread_frame",
    ],
)
def test_submission_rejects_invalid_review_then_accepts_repair_in_same_session(
    tmp_path, violation
):
    from examples.taichu.libero.robot_critic import PLUGIN_FILE

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise the DSH submission tool")
    valid = review([0.3, 0.3], frames=["data/images/initial.jpg"])
    invalid = copy.deepcopy(valid)
    if violation == "observe_increase":
        invalid["turns"][1]["value"] = 0.34
        expected = "observed but raised"
    elif violation == "observe_drop":
        invalid["turns"][1]["value"] = 0.1
        expected = "without budget_pressure"
    elif violation == "waste_increase":
        invalid["turns"][1].update(event="waste", value=0.4)
        expected = "wasted a call but raised"
    elif violation == "milestone_loss":
        invalid["turns"][0].update(event="grasp", retained=["M1"])
        expected = "without a losing event"
    elif violation == "wrong_episode":
        invalid["episode_id"] = "another-episode"
        expected = "wrong episode"
    elif violation == "missing_turn":
        invalid["turns"].pop()
        expected = "turns must be"
    elif violation == "unknown_milestone":
        invalid["turns"][0]["retained"] = ["missing"]
        expected = "unknown milestones"
    else:
        invalid["frames"] = ["data/images/unread.jpg"]
        expected = "never opened"
    data = tmp_path / "data"
    (data / "images").mkdir(parents=True)
    (data / "images/initial.jpg").write_bytes(b"image guard fixture")
    (data / "overview.json").write_text(json.dumps(dict(episode_id="ep1", n_turns=2)))
    audit = tmp_path / "audit.jsonl"
    completed = subprocess.run(
        [node, str(Path(__file__).with_name("value_submission_runner.mjs"))],
        input=json.dumps(dict(plugin=str(PLUGIN_FILE), payloads=[invalid, valid])),
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
        cwd=tmp_path,
        env={
            **os.environ,
            "VALUE_DSH_PYTHON": sys.executable,
            "VALUE_DSH_AUDIT": str(audit),
        },
    )
    result = json.loads(completed.stdout)
    rejected, accepted = result["results"]
    assert not rejected["ok"] and expected in rejected["error"]
    assert not rejected["fileExists"] and rejected["submissions"] == 0
    assert accepted["ok"] and accepted["fileExists"] and accepted["submissions"] == 1
    assert result["saved"] == valid


def test_observe_small_drop_matches_documented_tolerance():
    assert validate(review([0.3, 0.26]), "ep1", 2, set())["values"] == [0.3, 0.26]


def test_outer_retry_receives_validation_error_and_keeps_final_check(
    tmp_path, monkeypatch
):
    from examples.taichu.libero import robot_critic as critic

    task = tmp_path / "task"
    (task / "data").mkdir(parents=True)
    (task / "data/overview.json").write_text(
        json.dumps(dict(episode_id="ep1", n_turns=2))
    )
    prompts = []
    monkeypatch.setattr(critic, "_local_api_key", lambda _: "test-placeholder")

    async def create_process(*args, **kwargs):
        assert kwargs["env"]["VALUE_DSH_PYTHON"] == sys.executable
        patches = json.loads((tmp_path / "value.patch.json").read_text())
        provider = next(p for p in patches if p.get("id") == "llm-pi-ai")["config"][
            "providers"
        ]["local"]
        # The patch is reused across every outer retry, regardless of DSH_HOME.
        assert provider["headers"] == {"X-Session-ID": "ep1"}
        Path(kwargs["env"]["VALUE_DSH_AUDIT"]).write_text('{"loaded":true}\n')
        # Deliberately bypass the submission tool to exercise the final guard.
        result = review([0.3, 0.4] if not prompts else [0.3, 0.3])
        event = dict(
            type="final", reason=dict(kind="completed"), text=json.dumps(result)
        )
        kwargs["stdout"].write((json.dumps(event) + "\n").encode())

        class Process:
            returncode = 0

            async def communicate(self, data):
                prompts.append(data.decode())
                return b"", b""

        return Process()

    monkeypatch.setattr(critic.asyncio, "create_subprocess_exec", create_process)
    report = asyncio.run(
        critic.review_episode(
            task,
            episode_id="ep1",
            n_turns=2,
            endpoint="http://unused/v1",
            dsh_bin="unused",
        )
    )
    assert report["attempts"] == 2 and not report["zero_fallback"]
    assert report["values"] == [0.3, 0.3]
    assert "previous review was rejected" not in prompts[0]
    assert "observed but raised the value 0.3->0.4" in prompts[1]
