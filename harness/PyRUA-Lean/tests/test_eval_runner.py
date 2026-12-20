"""Offline tests for the portable evaluation runner."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).resolve().parents[1] / "evaluation"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import run_eval  # noqa: E402


def test_build_extra_body_handles_thinking_and_temperature():
    auto = run_eval.build_extra_body("{}", temperature=0.0, think="auto", thinking_token_budget=32768)
    assert auto == {"temperature": 0.0, "thinking_token_budget": 32768}

    enabled = run_eval.build_extra_body("{}", temperature=0.6, think="true", thinking_token_budget=16384)
    assert enabled == {
        "temperature": 0.6,
        "chat_template_kwargs": {"enable_thinking": True},
        "thinking_token_budget": 16384,
    }

    disabled = run_eval.build_extra_body(
        '{"thinking_token_budget": 32768}', temperature=0.0, think="false", thinking_token_budget=32768
    )
    assert disabled == {"temperature": 0.0, "chat_template_kwargs": {"enable_thinking": False}}


def test_default_manifests_load_and_select_smoke():
    assert set(run_eval.DEFAULT_MANIFESTS) == {"libero-pro", "robocasa", "robotwin", "all"}
    rows = run_eval.load_manifest(run_eval.DEFAULT_MANIFESTS["all"])
    assert len(rows) == 700
    smoke = run_eval.select_smoke_rows(rows)
    assert len(smoke) == 4


def test_build_play_command_applies_protocol_and_budgets(tmp_path):
    args = run_eval.parse_args(
        [
            "--model",
            "taichu",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--primitives",
            "no-vla",
            "--max-turns",
            "100",
            "--robocasa-composite-max-turns",
            "200",
        ]
    )
    extra = run_eval.build_extra_body("{}", temperature=0.0, think="auto", thinking_token_budget=32768)

    libero_row = {"id": "lib.0", "benchmark": "libero-pro", "suite": "libero_object_swap", "task": 0, "seed": 0}
    cmd_lib = run_eval.build_play_command(
        libero_row,
        python_bin="python3",
        episode_dir=tmp_path / "lib",
        cuda_device=1,
        base_url=args.base_url,
        extra_body=extra,
        args=args,
    )
    assert "--guides" in cmd_lib
    assert "--libero-type" in cmd_lib
    assert "--primitives" in cmd_lib and cmd_lib[cmd_lib.index("--primitives") + 1] == "no-vla"
    assert cmd_lib[cmd_lib.index("--max-turns") + 1] == "100"

    rc_row = {
        "id": "rc.0",
        "benchmark": "robocasa",
        "suite": "target",
        "task": "ArrangeVegetables",
        "seed": 1,
        "paper_group": "robocasa_composite",
        "paper_llm_call_budget": 100,
    }
    cmd_rc = run_eval.build_play_command(
        rc_row,
        python_bin="python3",
        episode_dir=tmp_path / "rc",
        cuda_device=0,
        base_url=args.base_url,
        extra_body=extra,
        args=args,
    )
    assert "--guides" not in cmd_rc
    assert cmd_rc[cmd_rc.index("--max-turns") + 1] == "200"


def test_summarize_manifest_run_separates_infra_and_keeps_denominator(tmp_path):
    rows = [
        {"id": "a", "benchmark": "libero-pro", "paper_group": "libero"},
        {"id": "b", "benchmark": "libero-pro", "paper_group": "libero"},
        {"id": "c", "benchmark": "robocasa", "paper_group": "robocasa_atomic"},
        {"id": "d", "benchmark": "robocasa", "paper_group": "robocasa_atomic"},
    ]
    ep_dir = tmp_path / "episodes"
    (ep_dir / "a").mkdir(parents=True)
    (ep_dir / "b").mkdir(parents=True)
    (ep_dir / "c").mkdir(parents=True)
    (ep_dir / "a" / "result.json").write_text(
        json.dumps({"environment_success": True, "status": "completed", "suite": "s", "task": 0, "seed": 0})
    )
    (ep_dir / "b" / "result.json").write_text(
        json.dumps({"environment_success": False, "status": "timeout", "suite": "s", "task": 1, "seed": 0})
    )
    (ep_dir / "c" / "result.json").write_text(
        json.dumps({"environment_success": False, "status": "planner_error", "suite": "target", "task": "T", "seed": 1})
    )

    summary = run_eval.summarize_manifest_run(rows, tmp_path)
    assert summary["total_manifest_rows"] == 4
    assert summary["valid_outcomes"] == 2
    assert summary["successes"] == 1
    assert summary["infra_errors"] == 1
    assert summary["timeouts"] == 1
    assert summary["missing"] == 1
    assert summary["sr_over_manifest"] == pytest.approx(0.25)
    assert summary["sr_over_valid"] == pytest.approx(0.5)
