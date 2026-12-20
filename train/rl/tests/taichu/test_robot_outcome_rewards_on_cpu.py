"""Outcome separation, capped GAE charges, replay and truthful reward metrics."""

import copy

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from verl import DataProto
from verl.experimental.fully_async_policy.robot_metrics import collect_metrics
from verl.trainer.ppo.robot_policy import (
    AlignmentState,
    audit_tool_xml,
    positive_credit_allowed,
    prepare_batch,
    request_cost_options,
    request_gae,
    terminal_outcome,
    terminal_return,
    trajectory_reward,
)

OPTIONS = dict(request_cost=0.01, request_cost_after=30)


def requests(n, exception=None, format_error=False):
    return [
        dict(
            request_index=i,
            start=i - 1,
            end=i,
            prompt_token_ids=[10] + list(range(12, 12 + i - 1)),
            token_ids=[11 + i],
            sampled_logprobs=[-3.0],
            token_versions=[0],
            format_error=format_error,
            calls=[
                dict(
                    name="python", result=dict(exception=exception, primitive_calls=[])
                )
            ]
            if exception
            else [],
        )
        for i in range(1, n + 1)
    ]


def batch(n=60):
    rows = np.empty(4, dtype=object)
    rows[:] = [requests(n) for _ in range(4)]
    response = list(range(12, 12 + n))
    return DataProto(
        batch=TensorDict(
            dict(
                input_ids=torch.tensor([[10] + response] * 4),
                prompts=torch.tensor([[10]] * 4),
                responses=torch.tensor([response] * 4),
                attention_mask=torch.ones(4, n + 1, dtype=torch.long),
                position_ids=torch.arange(n + 1).expand(4, -1),
                response_mask=torch.ones(4, n, dtype=torch.long),
                rollout_log_probs=torch.full((4, n), -3.0),
            ),
            batch_size=[4],
        ),
        non_tensor_batch=dict(
            robot_requests=rows,
            robot_values=np.zeros((4, n), dtype=object),
            robot_return=np.array([1.0, -0.35, 0.0, -0.15]),
            uid=np.array(["same"] * 4, dtype=object),
            robot_output=np.array(["a", "b", "c", "d"], dtype=object),
            robot_value_fallback=np.zeros(4),
            robot_episode=np.array(
                [
                    dict(environment_success=True),
                    dict(reason="timeout"),
                    dict(finish=dict(status="failure")),
                    dict(finish=dict(status="success")),
                ],
                dtype=object,
            ),
        ),
    )


@pytest.mark.parametrize(
    "episode,extra,outcome,value",
    [
        (
            dict(environment_success=True, finish=dict(status="failure")),
            {},
            "success",
            1.0,
        ),
        (dict(finish=dict(status="success")), {}, "false_success", -0.4),
        (dict(finish=dict(status="stuck"), reason="timeout"), {}, "early_stop", -0.2),
        ({}, {}, "early_stop", -0.2),
        (dict(reason="timeout"), {}, "budget_failure", 0.0),
        (dict(action_budget_exhausted=True), {}, "budget_failure", 0.0),
        ({}, dict(exhausted=True), "budget_failure", 0.0),
        ({}, dict(length_stop=True), "code_failure", -0.2),
        (dict(reason="code_memory_limit"), {}, "code_failure", -0.2),
    ],
)
def test_terminal_outcomes(episode, extra, outcome, value):
    assert terminal_outcome(episode, **extra) == (outcome, value)
    assert terminal_return(episode, **extra) == value


def test_repeated_code_errors_are_not_normal_budget_exploration():
    rows = requests(3, "SyntaxError: invalid syntax")
    assert terminal_outcome(dict(reason="timeout"), requests=rows) == (
        "code_failure",
        -0.2,
    )
    rows[-1]["calls"] = []
    assert terminal_outcome(dict(reason="timeout"), requests=rows) == (
        "budget_failure",
        0.0,
    )


@pytest.mark.parametrize(
    "reason",
    ["simulator_crash", "transport_error", "service_unavailable", "startup_timeout"],
)
def test_infrastructure_is_never_a_policy_failure(reason):
    with pytest.raises(ValueError, match="Infrastructure"):
        terminal_outcome(dict(reason=reason))


@pytest.mark.parametrize(
    "n,total", [(0, 1.0), (30, 1.0), (31, 0.99), (40, 0.90), (60, 0.70), (100, 0.70)]
)
def test_success_request_cost_and_cap(n, total):
    result = trajectory_reward(requests(n), 1.0, **OPTIONS)
    assert result["total"] == pytest.approx(total)
    assert result["terminal"] + sum(result["costs"]) == pytest.approx(total)
    assert result["request"] + result["format"] + result["code"] == pytest.approx(
        sum(result["costs"])
    )


@pytest.mark.parametrize("base", [0.0, -0.2, -0.4])
def test_failure_has_no_request_fee_and_errors_are_capped(base):
    assert trajectory_reward(requests(60), base, **OPTIONS)["total"] == base
    result = trajectory_reward(requests(60, "SyntaxError: bad"), base, **OPTIONS)
    assert result["request"] == 0
    assert result["code"] == pytest.approx(-0.10)
    assert result["total"] == pytest.approx(base - 0.10)


def test_format_charges_continue_after_both_caps():
    success = trajectory_reward(requests(100, "SyntaxError: bad", True), 1.0, **OPTIONS)
    assert success["format"] == pytest.approx(-2.0)
    assert success["total"] == pytest.approx(1 - 2.0 - 0.30)
    failure = trajectory_reward(requests(60, format_error=True), -0.2, **OPTIONS)
    assert failure["costs"] == pytest.approx([-0.02] * 60)
    assert failure["total"] == pytest.approx(-1.4)


@pytest.mark.parametrize(
    "exception,cost",
    [
        ("SyntaxError: bad", 0.03),
        ("NameError: missing", 0.02),
        ("RuntimeError: collision", 0.0),
        ("TimeoutError: service", 0.0),
    ],
)
def test_only_attributable_code_errors_are_charged(exception, cost):
    result = trajectory_reward(requests(1, exception), 0.0, **OPTIONS)
    assert result["code"] == pytest.approx(-cost)


def test_error_overlap_is_charged_once_and_cap_is_chronological():
    rows = requests(10, "SyntaxError: bad", True)
    result = trajectory_reward(rows, 0.0, **OPTIONS)
    assert result["format"] == pytest.approx(-0.20)
    assert result["costs"] == pytest.approx([-0.03] * 10)
    rows = requests(1, "NameError: missing")
    rows[0]["calls"][0]["result"]["primitive_calls"] = [dict(tool="move_to")]
    assert trajectory_reward(rows, 0.0, **OPTIONS)["code"] == pytest.approx(-0.01)


@pytest.mark.parametrize("replay", [False, True])
def test_full_charges_drive_sampled_gae_metrics_and_replay_without_double_charging(
    replay,
):
    data = batch()
    for rows in data.non_tensor_batch["robot_requests"]:
        for q in rows:
            q.update(standard_xml=True, calls=[python_call()])
    if replay:
        data.non_tensor_batch.update(
            robot_replay=np.array([True, False, False, False]),
            robot_replay_source=np.array(["old-cache", "", "", ""], dtype=object),
            robot_replay_all_failed=np.ones(4, dtype=bool),
            robot_fresh_outcome=np.array(["budget_failure"] * 4, dtype=object),
            robot_fresh_success=np.zeros(4, dtype=bool),
        )
    data, _, _ = prepare_batch(
        data,
        AlignmentState(),
        0,
        max_requests=1,
        advantage_scale=1.0,
        **OPTIONS,
    )
    np.testing.assert_allclose(
        data.non_tensor_batch["robot_return"], [1, 0, -0.2, -0.4]
    )
    totals = [0.7, 0.0, -0.2, -0.4]
    for i, rows in enumerate(data.non_tensor_batch["robot_requests"]):
        base = data.non_tensor_batch["robot_return"][i]
        costs = trajectory_reward(rows, base, **OPTIONS)["costs"]
        raw = request_gae([0.0] * len(rows), base, costs)
        for j, q in enumerate(rows):
            if data.batch["response_mask"][i, q["start"]]:
                expected = totals[i] - np.mean(totals) + raw[j] - np.mean(raw)
                assert data.batch["advantages"][i, q["start"]] == pytest.approx(
                    expected, abs=1e-7
                )
    assert "robot_code" not in data.batch
    metrics = collect_metrics(data, dict(step=1.0), 1, **OPTIONS)
    assert metrics["reward/mean"] == pytest.approx(np.mean(totals))
    assert metrics["reward/request_penalty/mean"] == pytest.approx(-0.075)
    assert metrics["reward/success/min"] == pytest.approx(0.7)
    assert metrics["reward/failure/max"] == 0
    assert metrics["reward/false_success_rate"] == (0 if replay else 0.25)
    assert metrics["reward/budget_failure_rate"] == (1 if replay else 0.25)
    # A fresh carrier reconstructed from the same raw replay record is charged once.
    again = batch()
    again.non_tensor_batch.update(copy.deepcopy(data.non_tensor_batch))
    again, _, _ = prepare_batch(
        again,
        AlignmentState(),
        0,
        max_requests=1,
        advantage_scale=1.0,
        **OPTIONS,
    )
    assert collect_metrics(again, dict(step=1.0), 1, **OPTIONS)[
        "reward/mean"
    ] == pytest.approx(np.mean(totals))


def test_request_cost_defaults_and_budget_reward():
    assert request_cost_options({}) == dict(request_cost=0.0, request_cost_after=30)
    assert terminal_return(dict(reason="timeout")) == 0.0
    assert trajectory_reward(requests(60), 0.0, request_cost=0.01)["total"] == 0.0


@pytest.mark.parametrize(
    "episode,exhausted,expected",
    [
        (dict(environment_success=True), False, 1.0),
        (dict(reason="finished"), True, 0.0),
        (dict(finish=dict(status="failure")), False, -0.2),
        (dict(finish=dict(status="success")), False, -0.4),
    ],
)
def test_agent_exports_raw_base_and_auditable_outcome(
    tmp_path, monkeypatch, episode, exhausted, expected
):
    import asyncio
    import json
    from types import SimpleNamespace as NS

    from omegaconf import OmegaConf

    pytest.importorskip("pyrualean")
    from examples.taichu.libero.agent_loop import RobotTrainingAgentLoop
    from examples.taichu.libero.robot_agent import RobotLiberoAgentLoop

    async def completed(self, params, **kwargs):
        return NS(
            response_ids=[12],
            extra_fields=dict(robot_output=str(tmp_path), robot_episode=episode),
        )

    monkeypatch.setattr(RobotTrainingAgentLoop, "run", completed)
    agent = object.__new__(RobotLiberoAgentLoop)
    agent.value_critic = None
    agent.context_exhausted = exhausted
    agent.requests = requests(1)
    agent.tokenizer = NS(decode=lambda *args, **kwargs: "done")
    agent.config = OmegaConf.create(dict(algorithm={}))
    output = asyncio.run(agent.run({}))
    assert output.reward_score == expected
    assert output.extra_fields["robot_return"] == expected
    assert (
        output.extra_fields["robot_outcome"]
        == terminal_outcome(episode, exhausted=exhausted)[0]
    )
    saved = json.loads((tmp_path / "training-requests.json").read_text())
    assert saved["reward"] == expected


def test_agent_infrastructure_failure_is_retried_before_scoring(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace as NS

    from omegaconf import OmegaConf

    pytest.importorskip("pyrualean")
    from pyrualean.integrations.verl.session import EpisodeUnavailable

    from examples.taichu.libero.agent_loop import RobotTrainingAgentLoop
    from examples.taichu.libero.robot_agent import RobotLiberoAgentLoop

    async def completed(self, params, **kwargs):
        return NS(
            response_ids=[12],
            extra_fields=dict(
                robot_output=str(tmp_path), robot_episode=dict(reason="simulator_crash")
            ),
        )

    monkeypatch.setattr(RobotTrainingAgentLoop, "run", completed)
    agent = object.__new__(RobotLiberoAgentLoop)
    agent.config = OmegaConf.create(dict(algorithm={}))
    with pytest.raises(EpisodeUnavailable, match="Infrastructure"):
        asyncio.run(agent.run({}))
    assert not (tmp_path / "training-requests.json").exists()


def test_code_charge_replaces_auxiliary_loss_and_blocks_positive_pure_error_credit():
    data = batch(2)
    for rows in data.non_tensor_batch["robot_requests"][:2]:
        rows[0]["calls"] = requests(1, "SyntaxError: bad")[0]["calls"]
    data, _, _ = prepare_batch(
        data, AlignmentState(), 0, advantage_scale=1.0, **OPTIONS
    )
    assert "robot_code" not in data.batch
    assert data.batch["advantages"][0, 0] == 0
    assert data.batch["robot_credit"][0, 0] == 0
    assert data.batch["advantages"][1, 0] < 0
    assert data.batch["robot_credit"][1, 0] == 1
    metrics = collect_metrics(data, dict(step=1.0), 1, **OPTIONS)
    assert metrics["reward/code_penalty/mean"] == pytest.approx(-0.015)


@pytest.mark.parametrize("explicit", [False, True])
def test_budget_evidence_survives_consumer_rescoring(explicit):
    data = batch(2)
    data.non_tensor_batch["robot_episode"][1] = dict(reason="finished")
    if explicit:
        data.non_tensor_batch["robot_budget_exhausted"] = np.array(
            [False, True, False, False]
        )
    else:
        data.non_tensor_batch["robot_requests"][1][-1]["calls"] = [
            dict(name="python", result=dict(error="action budget exhausted"))
        ]
    data, _, _ = prepare_batch(data, AlignmentState(), 0, **OPTIONS)
    assert data.non_tensor_batch["robot_outcome"][1] == "budget_failure"
    assert data.non_tensor_batch["robot_return"][1] == 0


PYTHON_XML = (
    "reasoning</think>\n<tool_call>\n<function=python>\n<parameter=code>\n"
    "print(1 < 2)\n</parameter>\n</function>\n</tool_call><|im_end|>"
)


def python_call():
    return dict(
        name="python",
        arguments={"code": "print(1 < 2)"},
        result={"cell": 1, "primitive_calls": []},
    )


@pytest.mark.parametrize(
    "xml,allowed",
    [
        (PYTHON_XML, True),
        (
            PYTHON_XML.replace(
                "<function=python>", "<function=python>\n<function=python>"
            ),
            False,
        ),
        (PYTHON_XML.replace("<parameter=code>", "<function=code>"), False),
        (PYTHON_XML.replace("</parameter>", ""), False),
        (PYTHON_XML.replace("print(1 < 2)", "pass"), False),
        (PYTHON_XML + PYTHON_XML, False),
        (PYTHON_XML + "extra", False),
    ],
)
def test_raw_xml_gates_positive_advantage_even_for_old_replay(xml, allowed):
    from types import SimpleNamespace

    data = batch(1)
    for rows in data.non_tensor_batch["robot_requests"]:
        rows[0]["calls"] = [python_call()]
    data.non_tensor_batch.update(
        robot_replay=np.array([True, False, False, False]),
        robot_replay_source=np.array(["cache", "", "", ""], dtype=object),
    )
    data, _, _ = prepare_batch(
        data,
        AlignmentState(),
        0,
        tokenizer=SimpleNamespace(decode=lambda *args, **kwargs: xml),
        **OPTIONS,
    )
    assert bool(data.batch["advantages"][0, 0] > 0) == allowed
    assert bool(data.batch["robot_credit"][0, 0]) == allowed
    assert data.batch["advantages"][3, 0] < 0
    assert data.batch["robot_credit"][3, 0] == 1
    assert data.non_tensor_batch["robot_requests"][0][0]["format_error"] == (
        not allowed
    )


@pytest.mark.parametrize(
    "receipt,allowed",
    [
        ({}, True),
        ({"error": "refused"}, True),
        ({"cell": 1, "exception": "RuntimeError: collision"}, True),
        ({"cell": 1, "primitive_calls": [{"ok": False}]}, True),
        (
            {
                "cell": 1,
                "primitive_calls": [{"ok": True, "reached": False, "truncated": True}],
            },
            True,
        ),
        ({"termination_reason": "action_budget_exhausted"}, True),
        ({"cell": 1, "exception": "TimeoutError: timed out"}, True),
        (
            {
                "cell": 1,
                "termination_reason": "code_memory_limit",
                "memory_limit": {"rss_bytes": 2, "limit_bytes": 1},
            },
            False,
        ),
        (
            {"cell": 1, "exception": "NameError: x", "primitive_calls": [{"ok": True}]},
            False,
        ),
        ({"cell": 1, "exception": "NameError: x", "primitive_calls": []}, False),
        ({"cell": 1, "exception": "SyntaxError: bad code"}, False),
    ],
)
def test_only_explicit_code_errors_block_positive_credit(receipt, allowed):
    from types import SimpleNamespace

    q = dict(token_ids=[1], calls=[dict(python_call(), result=receipt)])
    audit_tool_xml(q, SimpleNamespace(decode=lambda *args, **kwargs: PYTHON_XML))
    assert q["standard_xml"] and not q["format_error"]
    assert positive_credit_allowed(q) == allowed


def test_format_only_does_not_trigger_cap_metric():
    data = batch(20)
    for rows in data.non_tensor_batch["robot_requests"]:
        for q in rows:
            q["format_error"] = True
    data, _, _ = prepare_batch(data, AlignmentState(), 0, **OPTIONS)
    metrics = collect_metrics(data, dict(step=1.0), 1, **OPTIONS)
    assert metrics["reward/cost_cap_rate"] == 0
    assert metrics["reward/format_penalty/mean"] == pytest.approx(-0.4)


@pytest.mark.parametrize("status", ["failure", "stuck", "success"])
def test_valid_finish_does_not_apply_an_outcome_credit_filter(status):
    from types import SimpleNamespace

    xml = (
        f"<tool_call><function=finish><parameter=status>{status}</parameter>"
        "<parameter=summary>done</parameter></function></tool_call>"
    )
    q = dict(
        token_ids=[1],
        calls=[
            dict(
                name="finish",
                arguments=dict(status=status, summary="done"),
                result=dict(ok=True, status=status),
            )
        ],
    )
    audit_tool_xml(q, SimpleNamespace(decode=lambda *args, **kwargs: xml))
    assert q["standard_xml"]
    assert positive_credit_allowed(q)


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("outcome_filter", [False, True])
def test_outcome_direction_filter_and_explicit_errors_use_post_replay_result(
    monkeypatch, replay, outcome_filter
):
    from verl.experimental.fully_async_policy.robot_metrics import scalar_metrics
    from verl.trainer.ppo.robot_policy import request_sampling_options

    data = batch(6)
    for rows in data.non_tensor_batch["robot_requests"]:
        for q in rows:
            q.update(standard_xml=True, calls=[python_call()])
        rows[2]["format_error"] = True
        rows[3]["calls"][0]["result"]["exception"] = "NameError: typo"
        for q in rows[4:]:
            q["calls"][0]["result"]["primitive_calls"] = [
                dict(
                    tool="move_to",
                    ok=True,
                    steps_used=3000,
                    final_dist_m=0.0531,
                    kwargs={"tol": 0.003},
                )
            ]
    if replay:
        data.non_tensor_batch.update(
            robot_replay=np.array([True, False, False, False]),
            robot_replay_source=np.array(["cache", "", "", ""], dtype=object),
            robot_fresh_success=np.zeros(4, dtype=bool),
        )
    monkeypatch.setattr(
        AlignmentState,
        "advantages",
        lambda *args, **kwargs: ([[1, -1, 1, -1, 1, -1]] * 4, {}),
    )
    sampling = request_sampling_options({"robot_outcome_adv_filter": outcome_filter})
    data, signal, metrics = prepare_batch(
        data, AlignmentState(), 0, **sampling, **OPTIONS
    )
    assert signal
    expected = (
        [[1, 0, 0, 0, 1, 0]] + [[0, -1, 0, -1, 0, -1]] * 3
        if outcome_filter
        else [[1, -1, 0, -1, 1, -1]] * 4
    )
    assert data.batch["advantages"].tolist() == expected
    assert data.batch["robot_credit"].bool().equal(data.batch["advantages"].ne(0))
    logged = scalar_metrics(metrics)
    assert logged["robot/error_positive_filtered_requests"] == 4
    assert logged["robot/error_positive_filtered_ratio"] == pytest.approx(1 / 6)
    assert logged["robot/positive_adv_mass"] == pytest.approx(
        (2 if outcome_filter else 8) / 6
    )
    assert logged["robot/negative_adv_mass"] == pytest.approx(
        (9 if outcome_filter else 12) / 6
    )
    if outcome_filter:
        assert logged["robot/success_negative_filtered_requests"] == 3
        assert logged["robot/failure_positive_filtered_requests"] == 6
        assert logged["robot/success_negative_adv_filtered_ratio"] == 0.5
        assert logged["robot/failure_positive_adv_filtered_ratio"] == pytest.approx(
            1 / 3
        )
    else:
        assert "robot/success_negative_filtered_requests" not in logged
        assert "robot/failure_positive_filtered_requests" not in logged


@pytest.mark.parametrize("cap", [8, 24, -1])
@pytest.mark.parametrize("outcome_filter", [False, True])
def test_request_budget_is_spent_after_error_and_version_filters(
    monkeypatch, cap, outcome_filter
):
    from verl.experimental.fully_async_policy.robot_metrics import scalar_metrics

    data = batch(40)
    advantages = []
    for i, rows in enumerate(data.non_tensor_batch["robot_requests"]):
        sign = 1 if i == 0 else -1
        adv = [sign] * len(rows)
        for q in rows:
            q.update(standard_xml=True, calls=[python_call()], token_versions=[10])
        adv[:8] = [-sign] * 8
        adv[8:12] = [0] * 4
        adv[12:16] = [1] * 4
        for q in rows[12:16]:
            q["format_error"] = True
        for q in rows[16:20]:
            q["token_versions"] = [None]
        for q in rows[20:24]:
            q["token_versions"] = [0]
        for q in rows[24:28]:
            q["token_versions"] = [11]
        advantages.append(adv)
    monkeypatch.setattr(
        AlignmentState, "advantages", lambda *args, **kwargs: (advantages, {})
    )
    original = copy.deepcopy(data)
    pool = 12 if outcome_filter else 20
    count = pool if cap == -1 else min(cap, pool)
    data, signal, metrics = prepare_batch(
        data, AlignmentState(), 10, max_requests=cap, outcome_adv_filter=outcome_filter
    )
    mask = data.batch["response_mask"].bool()
    assert signal
    assert not mask[:, 8:28].any()
    if outcome_filter:
        assert not mask[:, :8].any()
    assert mask.sum(-1).tolist() == [count] * 4
    assert data.batch["advantages"][mask].ne(0).all()
    assert data.batch["robot_credit"][mask].eq(1).all()
    torch.testing.assert_close(
        data.batch["robot_weights"][mask], torch.full((4 * count,), pool / count / 40)
    )
    assert metrics["robot/trainable_requests"] == 4 * pool
    assert metrics["robot/selected_requests"] == count * 4
    assert metrics["robot/no_trainable_trajectories"] == 0
    logged = scalar_metrics(metrics)
    assert logged["robot/error_positive_filtered_ratio"] == pytest.approx(4 / 40)
    repeat, _, _ = prepare_batch(
        original,
        AlignmentState(),
        10,
        max_requests=cap,
        outcome_adv_filter=outcome_filter,
    )
    assert repeat.batch["response_mask"].equal(data.batch["response_mask"])


@pytest.mark.parametrize("reason", ["zero", "format", "code", "version", "direction"])
def test_no_trainable_requests_preserves_trajectory_normalization(monkeypatch, reason):
    data = batch(12)
    advantages = []
    for i, rows in enumerate(data.non_tensor_batch["robot_requests"]):
        sign = 1 if i == 0 else -1
        value = 0 if reason == "zero" else 1 if reason in ("format", "code") else sign
        if reason == "direction":
            value = -sign
        advantages.append([value] * 12)
        for q in rows:
            q.update(standard_xml=True, calls=[python_call()])
            if reason == "version":
                q["token_versions"] = [None]
            elif reason == "format":
                q["format_error"] = True
            elif reason == "code":
                q["calls"][0]["result"]["exception"] = "NameError: missing variable"
    monkeypatch.setattr(
        AlignmentState, "advantages", lambda *args, **kwargs: (advantages, {})
    )
    state = AlignmentState()
    data, signal, metrics = prepare_batch(
        data, state, 0, max_requests=8, outcome_adv_filter=reason == "direction"
    )
    assert not signal
    assert not data.batch["response_mask"].any()
    assert not data.batch["robot_weights"].any()
    assert metrics["robot/trainable_requests"] == 0
    assert metrics["robot/selected_requests"] == 0
    assert metrics["robot/no_trainable_trajectories"] == 4
    assert data.meta_info["robot_valid_trajectories"] == 4
    assert state.valid_trajectories == 4
