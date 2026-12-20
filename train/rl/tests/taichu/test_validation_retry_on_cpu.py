"""Retry, failure metrics and cleanup boundaries without simulator/GPU calls."""

import ast
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from ray.exceptions import RayTaskError

from verl.experimental.fully_async_policy.validation_retry import (
    generate_validation_samples,
    is_validation_infrastructure_error,
    validate_with_retry,
)


@pytest.mark.parametrize("retry_fails", [False, True])
def test_only_failed_case_moves_to_another_warm_worker(tmp_path, retry_fails):
    calls = []

    class Prompts:
        meta_info = {"validate": True, "global_steps": 60}

        def __len__(self):
            return 4

        def __getitem__(self, key):
            return NS(index=key.start, meta_info=dict(self.meta_info))

    async def case(worker, sample):
        warm = sample.meta_info.get("__validation_warm_retry__", False)
        calls.append((sample.index, worker, warm))
        if sample.index == 0 and (not warm or retry_fails):
            raise TimeoutError("simulator unavailable")
        await asyncio.sleep(0.001)
        return sample.index

    async def run():
        workers = [
            NS(
                generate_sequences=NS(
                    remote=lambda sample, w=w: asyncio.create_task(case(w, sample))
                )
            )
            for w in range(2)
        ]
        return await generate_validation_samples(
            workers, Prompts(), retries=1, retry_delay_s=0, failure_dir=tmp_path
        )

    if retry_fails:
        with pytest.raises(TimeoutError, match="1/4 validation cases unavailable"):
            asyncio.run(run())
    else:
        assert asyncio.run(run()) == [0, 1, 2, 3]
    assert len(calls) == 5
    assert [c for c in calls if c[0] == 0] == [(0, 0, False), (0, 1, True)]
    assert all(sum(c[0] == index for c in calls) == 1 for index in (1, 2, 3))


def test_warm_pool_retry_never_launches_a_new_process(tmp_path, monkeypatch):
    from pyrualean.integrations.verl.session import EpisodeUnavailable

    from examples.taichu.libero.sim_pool import PersistentSimPool

    config = {"python": "/usr/bin/python3", "sim_pool_require_reuse": True}
    pool = PersistentSimPool(max_idle=2, max_episodes_per_worker=32)
    monkeypatch.setattr(
        "examples.taichu.libero.sim_pool.PersistentSimWorker.launch",
        lambda self: pytest.fail("Warm-only retry launched a simulator"),
    )
    with pytest.raises(EpisodeUnavailable, match="No healthy idle simulator"):
        pool.acquire(config, pool_log_dir=tmp_path)
    worker = NS(
        alive=True, closed=False, process=None, last_task_key=None, episodes_served=1
    )
    pool.release(worker, config, healthy=True)
    assert pool.acquire(config, pool_log_dir=tmp_path) == (worker, True)


@pytest.mark.parametrize("confirmed_turns", [None, 3])
@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("robot", ["libero", "RoboTwin"])
def test_validation_uses_native_success_without_critic_or_evidence(
    confirmed_turns, reuse, robot
):
    path = Path(__file__).resolve().parents[2] / "examples/taichu/libero/robot_agent.py"
    cls = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "RobotLiberoAgentLoop"
    )
    method = next(
        n for n in cls.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "run"
    )
    cls.body = [method]
    cls.bases = [ast.Name(id="FakeBase", ctx=ast.Load())]

    class FakeBase:
        async def run(self, sampling_params, **kwargs):
            assert self.value_critic is None
            assert self.sim_rpc_retries == 0
            assert self.episode_config.get("sim_pool_force_fresh", False) is reuse
            assert "sim_pool_require_reuse" not in self.episode_config
            extra_fields = {"robot_episode": {"environment_success": True}}
            if confirmed_turns is not None:
                extra_fields["robot_confirmed_assistant_turns"] = confirmed_turns
            return NS(reward_score=-0.15, extra_fields=extra_fields)

    from verl.experimental.fully_async_policy.robot_progress import task_key

    namespace = {"FakeBase": FakeBase, "task_key": task_key}
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
            str(path),
            "exec",
        ),
        namespace,
    )
    agent = namespace["RobotLiberoAgentLoop"]()
    agent.robot_name = robot
    agent.value_critic, agent.sim_pool_reuse, agent.episode_config = (
        {},
        reuse,
        {},
    )
    output = asyncio.run(
        agent.run({}, __validate__=True, __validation_warm_retry__=True)
    )
    assert output.reward_score == 1.0
    assert output.extra_fields["reward_extra_info"] == {
        "acc": 1.0,
        "native_reward": 1.0,
    }
    assert "robot_confirmed_assistant_turns" not in output.extra_fields


@pytest.mark.parametrize("failures", [0, 1, 2])
def test_validation_retry_and_no_fabricated_scores(tmp_path, failures):
    attempts = []

    async def validate():
        attempts.append(1)
        if len(attempts) <= failures:
            raise RayTaskError(
                "validate", "simulator RPC timed out", TimeoutError("timed out")
            )
        return {"val-core/acc": 0.5}

    result = asyncio.run(
        validate_with_retry(
            NS(do_validate=NS(remote=validate)),
            step=60,
            retries=1,
            retry_delay_s=0,
            continue_on_error=True,
            failure_dir=tmp_path,
        )
    )
    assert len(attempts) == min(failures + 1, 2)
    assert result["val-status/failed"] == int(failures == 2)
    if failures == 2:
        assert "val-core/acc" not in result
    else:
        assert result["val-core/acc"] == 0.5
    if failures:
        records = [
            json.loads(s)
            for s in (tmp_path / "infra-failures.jsonl").read_text().splitlines()
        ]
        assert len(records) == failures
        assert records[0]["will_retry"] is True
        assert records[0]["step"] == 60


@pytest.mark.parametrize(
    "error", [RuntimeError("invalid config"), asyncio.CancelledError()]
)
def test_does_not_swallow_programming_errors_or_cancellation(tmp_path, error):
    async def validate():
        raise error

    with pytest.raises(type(error)):
        asyncio.run(
            validate_with_retry(
                NS(do_validate=NS(remote=validate)),
                step=60,
                retries=1,
                retry_delay_s=0,
                continue_on_error=True,
                failure_dir=tmp_path,
            )
        )
    assert not (tmp_path / "infra-failures.jsonl").exists()


def test_nested_ray_error_is_classified():
    from pyrualean.integrations.verl.session import EpisodeUnavailable

    inner = RayTaskError("worker", "trace", EpisodeUnavailable("RPC failed"))
    assert is_validation_infrastructure_error(RayTaskError("rollouter", "trace", inner))
    assert not is_validation_infrastructure_error(
        RayTaskError("rollouter", "trace", ValueError("bad mask"))
    )


def test_validation_cancels_sibling_rpcs_before_retry():
    # Exercise the real manager method without importing GPU backend registries.
    path = (
        Path(__file__).resolve().parents[2]
        / "verl/experimental/agent_loop/agent_loop.py"
    )
    cls = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "AgentLoopManager"
    )
    method = next(
        n
        for n in cls.body
        if isinstance(n, ast.AsyncFunctionDef) and n.name == "_generate_worker_batches"
    )
    method.decorator_list = []
    calls, tasks = [], []

    def cancel(task, force):
        task.cancel()

    namespace = dict(asyncio=asyncio, ray=NS(cancel=cancel), DataProto=object)
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
        namespace,
    )

    async def run():
        async def worker(index):
            try:
                await asyncio.sleep(0.01)
                if index == 0:
                    raise TimeoutError("RPC failed")
                await asyncio.sleep(20)
            finally:
                calls.append(index)

        def remote(index):
            task = asyncio.create_task(worker(index))
            tasks.append(task)
            return task

        manager = NS(
            agent_loop_workers=[
                NS(generate_sequences=NS(remote=remote)) for _ in range(2)
            ]
        )
        prompts = NS(
            non_tensor_batch={"priority": [0, 1]},
            meta_info={"validate": True},
            chunk=lambda n: [0, 1],
        )
        with pytest.raises(TimeoutError):
            await namespace["_generate_worker_batches"](manager, prompts)
        assert sorted(calls) == [0, 1]
        assert all(task.done() for task in tasks)

    asyncio.run(run())
