"""Validation passes queued training without interrupting running episodes."""

import ast
import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from examples.taichu.libero.simulator_admission import (
    SimulatorAdmission,
    initial_validation_attempt,
    set_validation_priority,
    simulator_slots,
)


def test_all_validation_precedes_queued_training_and_running_episode_finishes():
    async def run():
        slots = SimulatorAdmission(1)
        active = asyncio.Event()
        finish_running = asyncio.Event()
        order = []

        async def episode(name, validation=False):
            async with slots.slot(validation=validation):
                order.append(name)
                if name == "running":
                    active.set()
                    await finish_running.wait()

        running = asyncio.create_task(episode("running"))
        await active.wait()
        train = asyncio.create_task(episode("queued training"))
        await asyncio.sleep(0)
        await slots.set_validation_priority(True)
        validation = [
            asyncio.create_task(episode(f"validation {n}", True)) for n in range(4)
        ]
        finish_running.set()
        await asyncio.wait_for(asyncio.gather(running, *validation), 1)
        assert order == ["running", *[f"validation {n}" for n in range(4)]]
        assert not train.done()  # Barrier lasts for the whole validation round.
        await slots.set_validation_priority(False)
        await asyncio.wait_for(train, 1)
        assert order[-1] == "queued training"
        assert slots.active == 0

    asyncio.run(run())


def test_barrier_before_first_episode_and_cancelled_waiter_do_not_leak_slots():
    async def run():
        await set_validation_priority(True)
        slots = simulator_slots(1)

        async def episode(validation):
            async with slots.slot(validation=validation):
                return validation

        train = asyncio.create_task(episode(False))
        await asyncio.sleep(0)
        assert not train.done()
        async with slots.slot(validation=True):
            waiting = asyncio.create_task(episode(True))
            await asyncio.sleep(0)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
        assert slots.validation_waiters == 0
        await set_validation_priority(False)
        assert await asyncio.wait_for(train, 1) is False
        assert slots.active == 0

    asyncio.run(run())


def test_cancelled_active_episode_releases_capacity():
    async def run():
        slots = SimulatorAdmission(1)
        active = asyncio.Event()

        async def episode():
            async with slots.slot(validation=True):
                active.set()
                await asyncio.Event().wait()

        task = asyncio.create_task(episode())
        await active.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert slots.active == 0
        async with slots.slot():
            assert slots.active == 1

    asyncio.run(run())


def _manager(base):
    # Run the production manager methods with local RPCs, without Ray/GPU setup.
    path = (
        Path(__file__).resolve().parents[2] / "examples/taichu/libero/async_rollout.py"
    )
    cls = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "RobotAsyncAgentLoopManager"
    )
    scope = dict(
        asyncio=asyncio,
        logger=logging.getLogger(__name__),
        auto_await=lambda f: f,
        FullyAsyncAgentLoopManager=base,
    )
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), scope)
    return scope[cls.name].__new__(scope[cls.name])


@pytest.mark.parametrize("outcome", ["success", "failure", "cancel", "enable_failure"])
def test_manager_barrier_covers_all_workers_and_always_restores_training(outcome):
    async def run():
        gates = [SimulatorAdmission(1), SimulatorAdmission(1)]
        entered = asyncio.Event()
        finish = asyncio.Event()

        class Base:
            robot_name = "test robot"

            async def generate_sequences(self, prompts):
                assert all(g.validation_only for g in gates)
                entered.set()
                if outcome == "failure":
                    raise TimeoutError("validation unavailable after retries")
                await finish.wait()
                return "validated"

        manager = _manager(Base)
        manager.config = NS(async_training={})
        calls = []

        async def change(index, enabled, expected_initial=None):
            calls.append((index, enabled))
            await gates[index].set_validation_priority(enabled)
            if outcome == "enable_failure" and index == 1 and enabled:
                raise RuntimeError("control RPC failed")

        manager.agent_loop_workers = [
            NS(
                set_validation_priority=NS(
                    remote=lambda enabled, expected=None, i=i: change(
                        i, enabled, expected
                    )
                )
            )
            for i in range(2)
        ]
        task = asyncio.create_task(
            manager.generate_sequences(NS(meta_info={"validate": True}))
        )
        if outcome == "enable_failure":
            with pytest.raises(RuntimeError, match="control RPC failed"):
                await task
        else:
            await asyncio.wait_for(entered.wait(), 1)
            if outcome == "cancel":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            elif outcome == "failure":
                with pytest.raises(TimeoutError):
                    await task
            else:
                assert all(g.validation_only for g in gates)
                finish.set()
                assert await task == "validated"
        assert all(not g.validation_only for g in gates)
        assert set(calls) == {(0, True), (1, True), (0, False), (1, False)}

    asyncio.run(run())


def test_manager_reopens_spare_slots_before_validation_finishes():
    async def run():
        slots = simulator_slots(3)
        finish = asyncio.Event()
        started = [asyncio.Event(), asyncio.Event()]
        training_started = asyncio.Event()
        calls = []

        async def initial(index):
            async with initial_validation_attempt(True):
                async with slots.slot(validation=True):
                    started[index].set()
                    await finish.wait()

        async def training():
            async with slots.slot():
                training_started.set()

        class Base:
            robot_name = "test robot"

            async def generate_sequences(self, prompts):
                assert slots.validation_only
                train = asyncio.create_task(training())
                cases = [asyncio.create_task(initial(i)) for i in range(2)]
                await asyncio.gather(*(event.wait() for event in started))
                # Both validation cases are still running. The third, spare
                # slot must now admit queued training, not wait for completion.
                await asyncio.wait_for(training_started.wait(), 1)
                assert slots.active == 2
                assert not finish.is_set()
                finish.set()
                await asyncio.gather(train, *cases)
                return "validated"

        manager = _manager(Base)
        manager.config = NS(async_training={"validation_per_sample_retry": True})

        async def change(enabled, expected=None):
            calls.append((enabled, expected))
            await set_validation_priority(enabled, expected)

        manager.agent_loop_workers = [NS(set_validation_priority=NS(remote=change))]

        class Prompts:
            meta_info = {"validate": True}

            def __len__(self):
                return 2

        assert (
            await asyncio.wait_for(manager.generate_sequences(Prompts()), 2)
            == "validated"
        )
        assert calls == [(True, 2), (False, None)]
        assert slots.active == 0
        assert not slots.validation_only

    asyncio.run(run())


def test_retry_has_priority_after_training_reopens():
    async def run():
        slots = SimulatorAdmission(1)
        order = []

        async def episode(name, validation=False):
            async with slots.slot(validation=validation):
                order.append(name)

        async with slots.slot():
            train = asyncio.create_task(episode("queued training"))
            await asyncio.sleep(0)
            retry = asyncio.create_task(episode("validation retry", True))
            await asyncio.sleep(0)
        await asyncio.wait_for(asyncio.gather(train, retry), 1)
        assert order == ["validation retry", "queued training"]

    asyncio.run(run())


def test_retry_does_not_count_as_another_initial_admission():
    async def run():
        await set_validation_priority(True, 1)
        slots = simulator_slots(2)
        async with initial_validation_attempt(False):
            async with slots.slot(validation=True):
                pass
        await asyncio.sleep(0)
        assert slots.validation_only
        async with initial_validation_attempt(True):
            async with slots.slot(validation=True):
                assert not slots.validation_only
        await set_validation_priority(False)

    asyncio.run(run())


@pytest.mark.parametrize("cancel", [False, True])
def test_initial_attempt_failure_before_slot_resolves_reservation(cancel):
    async def run():
        await set_validation_priority(True, 1)
        slots = simulator_slots(1)
        with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
            async with initial_validation_attempt(True):
                if cancel:
                    raise asyncio.CancelledError()
                raise TimeoutError("failed before simulator admission")
        assert not slots.validation_only
        await set_validation_priority(False)

    asyncio.run(run())


def test_worker_without_validation_cases_keeps_training_slots_available():
    async def run():
        await set_validation_priority(True, 0)
        slots = simulator_slots(1)
        assert not slots.validation_only
        async with slots.slot():
            assert slots.active == 1

    asyncio.run(run())


def test_worker_resumes_without_waiting_for_other_workers():
    async def run():
        slots = simulator_slots(3)
        finish = asyncio.Event()
        other_pending = []

        class Base:
            robot_name = "test robot"

            async def generate_sequences(self, prompts):
                # Simulate this worker's two initial cases while the other
                # worker still has two unadmitted cases. No global wait RPC.
                async def initial():
                    async with initial_validation_attempt(True):
                        async with slots.slot(validation=True):
                            await finish.wait()

                cases = [asyncio.create_task(initial()) for _ in range(2)]
                await asyncio.sleep(0)
                assert not slots.validation_only
                assert other_pending == [2]
                async with slots.slot():
                    assert slots.active == 3
                finish.set()
                await asyncio.gather(*cases)

        manager = _manager(Base)
        manager.config = NS(async_training={"validation_per_sample_retry": True})

        async def change_other(enabled, expected):
            if enabled:
                other_pending.append(expected)

        manager.agent_loop_workers = [
            NS(set_validation_priority=NS(remote=set_validation_priority)),
            NS(set_validation_priority=NS(remote=change_other)),
        ]

        class Prompts:
            meta_info = {"validate": True}

            def __len__(self):
                return 4

        await asyncio.wait_for(manager.generate_sequences(Prompts()), 1)

    asyncio.run(run())


def test_worker_resumes_training_before_episode_rpc_returns(monkeypatch):
    from examples.taichu.libero.manager import RobotAgentLoopWorker
    from verl.experimental.agent_loop.agent_loop import AgentLoopWorker

    async def run():
        slots = simulator_slots(1)
        finish = asyncio.Event()
        entered = asyncio.Event()

        async def generate(self, batch):
            async def trajectory():
                async with slots.slot(validation=True):
                    entered.set()
                    await finish.wait()
                return "completed"

            # The real worker also launches child tasks for its trajectories.
            return await asyncio.create_task(trajectory())

        monkeypatch.setattr(AgentLoopWorker, "generate_sequences", generate)
        worker = RobotAgentLoopWorker.__new__(RobotAgentLoopWorker)
        await worker.set_validation_priority(True, 1)
        task = asyncio.create_task(
            worker.generate_sequences(NS(meta_info={"validate": True}))
        )
        await asyncio.wait_for(entered.wait(), 1)
        assert not task.done()
        assert not slots.validation_only
        await worker.set_validation_priority(False)
        finish.set()
        assert await task == "completed"

    asyncio.run(run())
