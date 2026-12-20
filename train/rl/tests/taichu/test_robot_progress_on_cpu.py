"""Native progress cohorts, replay isolation, credit denominators and resume."""

import numpy as np
import pytest

from tests.taichu.test_robot_outcome_rewards_on_cpu import OPTIONS, batch
from tests.taichu.test_success_replay_on_cpu import group, store
from verl.experimental.fully_async_policy.difficulty_sampling import DifficultyStarts
from verl.experimental.fully_async_policy.robot_metrics import (
    collect_metrics,
    scalar_metrics,
)
from verl.experimental.fully_async_policy.robot_progress import (
    fresh_progress_metrics,
    task_key,
    task_success_metrics,
    trajectory_progress,
)
from verl.trainer.ppo.robot_policy import AlignmentState, prepare_batch


def test_coverage_counts_tasks_not_seeds_and_restores_recent_window():
    keys = [("libero", "libero_10", 3, s) for s in [1000, 1001]] + [
        ("libero", "libero_10", 9, 1000)
    ]
    sampler = DifficultyStarts(keys)
    sampler.observe(keys[0], True, "success")
    sampler.observe(keys[1], False, "failure")
    assert not sampler.observe(keys[0], True, "success")  # deduplicate receipts
    m = sampler.get_metrics()
    assert m["progress/tasks/total"] == 2
    assert m["progress/tasks/ever_succeeded"] == 1
    assert m["progress/tasks/never_succeeded"] == m["progress/tasks/untried"] == 1
    assert m["progress/starts/ever_succeeded"] == 1
    assert m["progress/starts/never_succeeded"] == 2
    assert m["progress/recent/episodes"] == 2
    assert m["progress/recent/task_macro_success_rate"] == 0.5
    assert not any("/task/" in key for key in m)
    clone = DifficultyStarts(keys)
    clone.load_state_dict(sampler.state_dict())
    assert clone.get_metrics() == m
    saved = sampler.state_dict()
    saved["state"].pop("progress_recent")  # previous checkpoints remain compatible
    clone = DifficultyStarts(keys)
    clone.load_state_dict(saved)
    assert clone.get_metrics()["progress/tasks/ever_succeeded"] == 1
    assert clone.get_metrics()["progress/recent/episodes"] == 0


def test_recent_window_is_bounded_and_task_macro_is_not_episode_weighted():
    sampler = DifficultyStarts([("libero", "goal", i, 1000) for i in [0, 1]])
    for i in range(4100):
        sampler.observe(sampler.keys[0], False, str(i))
    sampler.observe(sampler.keys[1], True, "new")
    m = sampler.get_metrics()
    assert m["progress/recent/episodes"] == 4096
    assert m["progress/recent/task_macro_success_rate"] == 0.5
    assert m["progress/recent/success_rate"] == 1 / 4096


@pytest.mark.parametrize("reverse", [False, True])
def test_dashboard_metrics_use_canonical_names_without_merging_cohorts(reverse):
    metrics = {
        "fully_async/progress/recent/success_rate": 0.2,
        "progress/recent/success_rate": 0.3,
        "progress/batch/success_rate": 0.4,
        "fully_async/progress/tasks/ever_succeeded": np.int64(12),
        "fully_async/difficulty/pool/middle": 100,
        "difficulty/training/middle/fraction": 0.5,
        "fully_async/processing_time/avg": 20,
        "fully_async/processing_time/tp50": 18,
        "fully_async/processing_time/tp95": 40,
        "fully_async/processing_time/tp99": 60,
        "fully_async/processing_time/max": 65,
        "fully_async/monitor/queue/mq_queue_size": 4,
        "fully_async/count/current_param_version": 7,
        "fully_async/partial/partial_ratio": 0.1,
        "robot/native_success_rate": 0.4,
        "reward/outcome/success_rate": 0.4,
        "reward/success_rate": 0.4,
        "robot/return_mean": -0.1,
        "reward/terminal/mean": -0.1,
        "robot/value_queue_s": 1,
        "robot/value_queue_s/mean": 2,
        "robot/value_review_s": 3,
        "robot/value_review_s/mean": 4,
        "reward/false_success_rate": 0.1,
        "reward/outcome/false_success_rate": 0.1,
        "reward/budget_failure_rate": 0.2,
        "reward/outcome/budget_failure_rate": 0.2,
    }
    if reverse:
        metrics = dict(reversed(metrics.items()))
    before = dict(metrics)
    logged = scalar_metrics(metrics)
    assert metrics == before
    assert logged == {
        "progress/recent/success_rate": 0.3,
        "progress/batch/success_rate": 0.4,
        "progress/tasks/ever_succeeded": 12,
        "difficulty/pool/middle": 100,
        "difficulty/training/middle/fraction": 0.5,
        "timing_s/agent_loop/generate_sequences/mean": 20,
        "timing_s/agent_loop/generate_sequences/p50": 18,
        "timing_s/agent_loop/generate_sequences/p95": 40,
        "timing_s/agent_loop/generate_sequences/p99": 60,
        "timing_s/agent_loop/generate_sequences/max": 65,
        "fully_async/monitor/queue/mq_queue_size": 4,
        "fully_async/count/current_param_version": 7,
        "fully_async/partial/partial_ratio": 0.1,
        "reward/success_rate": 0.4,
        "reward/terminal/mean": -0.1,
        "robot/value_queue_s/mean": 2,
        "robot/value_review_s/mean": 4,
        "reward/outcome/false_success_rate": 0.1,
        "reward/outcome/budget_failure_rate": 0.2,
    }


def test_diagnostics_use_per_call_physics_steps_and_missing_receipts_are_unknown():
    rows = [
        dict(
            calls=[
                dict(result=dict(env_steps=5)),
                dict(result=dict(env_steps=3, error="bad")),
            ]
        )
    ]
    p = trajectory_progress(rows, dict(env_steps=8), task="libero/goal/0")
    assert p["requests"] == 1 and p["tool_errors"] == 1 and p["tail_env_steps"] == 8
    unknown = trajectory_progress([dict(calls=[dict(result={})])], {})
    m = fresh_progress_metrics(
        [p, unknown], [True, False], ["success", "budget_failure"]
    )
    assert m["progress/success/requests/p90"] == 1
    assert m["progress/success/tool_error_rate"] == 0.5
    assert m["progress/batch/tasks_observed"] == 1
    assert not any("/task/" in key for key in m)
    assert m["progress/budget_failure/tail10_zero_env_steps_rate_observations"] == 0
    assert "progress/budget_failure/tail10_zero_env_steps_rate" not in m
    assert (
        task_key(dict(robot="robotwin", cell=dict(suite="demo", task="a/b")))
        == "robotwin/demo/a%2Fb"
    )


def test_batch_credit_shares_have_explicit_denominators_and_zero_signal_flag():
    b, _, _ = prepare_batch(batch(3), AlignmentState(), 0, **OPTIONS)
    b.non_tensor_batch.update(
        robot_replay=np.array([True, False, False, False]),
        robot_replay_all_failed=np.zeros(4, dtype=bool),
    )
    # Fix the selected-token population so this tests metric denominators,
    # independently of which requests the training sampler keeps.
    b.batch["response_mask"].fill_(1)
    b.batch["robot_credit"].zero_()
    b.batch["robot_credit"][0, :2] = 1
    b.batch["robot_credit"][1, :1] = 1
    before = b.batch["response_mask"].clone()
    m = collect_metrics(b, {"step": 1.0}, 1, **OPTIONS)
    assert m["training/task_credit_fraction"] == 3 / 12
    assert m["replay/task_credit_share"] == 2 / 3
    assert m["training/fresh_task_credit_fraction"] == 1 / 12
    assert m["training/fresh_credit_retention_fraction"] == 1 / 9
    assert (b.batch["response_mask"] == before).all()
    b.batch["robot_credit"].zero_()
    m = collect_metrics(b, {"step": 1.0}, 1, **OPTIONS)
    assert m["training/task_credit_available"] == 0
    assert m["replay/task_credit_share"] == 0


def test_replay_preserves_original_failure_efficiency(tmp_path):
    cache = store(tmp_path)
    success = group(tmp_path, "success", True)
    failed = group(tmp_path, "failed")
    for b, requests in [(success, 2), (failed, 60)]:
        b.non_tensor_batch["robot_progress"] = np.array(
            [
                dict(
                    task="libero/goal/0",
                    requests=requests,
                    tool_calls=2,
                    tool_errors=0,
                    env_steps=0,
                    wall_s=1,
                    tail_env_steps=0,
                )
                for _ in range(4)
            ],
            dtype=object,
        )
    cache.process(success)
    cache.process(failed)
    assert failed.non_tensor_batch["robot_progress"][-1]["requests"] == 2
    assert failed.non_tensor_batch["robot_fresh_progress"][-1]["requests"] == 60
    b, _, _ = prepare_batch(failed, AlignmentState(), 100)
    m = collect_metrics(b, {"step": 1.0}, 1)
    assert m["progress/failure/requests/median"] == 60
    assert m["progress/success/episodes"] == 0
    assert m["progress/batch/success_rate"] == 0


def test_validation_native_metrics_are_task_equal():
    m = task_success_metrics(
        ["a", "a", "a", "b"], [1, 1, 1, 0], prefix="validation/native"
    )
    assert m["validation/native/success_rate"] == 0.75
    assert m["validation/native/task_macro_success_rate"] == 0.5
    assert m["validation/native/tasks_succeeded"] == 1
    assert not any("/task/" in key for key in m)
    with pytest.raises(ValueError):
        task_success_metrics(["a"], [], prefix="validation/native")


def test_validation_aggregation_keeps_task_metadata_out_of_numeric_rewards():
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    infos = dict(
        acc=[1.0, 1.0, 1.0, 0.0],
        native_reward=[1.0, 1.0, 1.0, 0.0],
        native_task_key=["libero/goal/0"] * 3 + ["libero/goal/1"],
    )
    m = RayPPOTrainer._val_metrics_update(
        None, np.array(["libero"] * 4), ["u1", "u2", "u3", "u4"], infos, []
    )
    assert m["validation/native/task_macro_success_rate"] == 0.5
    assert m["validation/native/success_rate"] == 0.75
    assert not any("/task/" in key for key in m)
    assert any(k.startswith("val-core/") for k in m)
    assert not any("native_task_key" in k for k in m)
    assert "native_task_key" in infos  # original validation dump metadata preserved


def test_validation_identity_uses_dataset_row_override(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from examples.taichu.libero.agent_loop import RobotTrainingAgentLoop
    from examples.taichu.libero.robot_agent import RobotLiberoAgentLoop

    async def completed(self, params, **kwargs):
        return SimpleNamespace(
            extra_fields=dict(robot_episode=dict(environment_success=True))
        )

    monkeypatch.setattr(RobotTrainingAgentLoop, "run", completed)
    agent = object.__new__(RobotLiberoAgentLoop)
    agent.episode_config = dict(robot="libero", cell=dict(suite="libero_10", task=0))
    output = asyncio.run(
        agent.run(
            {},
            __validate__=True,
            extra_info=dict(robot_episode=dict(cell=dict(task=9))),
        )
    )
    assert (
        output.extra_fields["reward_extra_info"]["native_task_key"]
        == "libero/libero_10/9"
    )
    assert output.reward_score == 1
