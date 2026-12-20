"""Budget ownership across reset, action chunks, episode outcome and reward."""

import json
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from examples.taichu.libero.budget import (
    ACTION_BUDGET_REASON,
    LiberoBudgetEpisodeMixin,
    PolicyStepBudgetEnvMixin,
    configure_policy_step_budget,
)
from verl.trainer.ppo.robot_policy import code_label, terminal_return


class FakeRLinf:
    def __init__(self):
        self.cfg = configure_policy_step_budget(
            NS(max_episode_steps=20, init_params={"horizon": 20})
        )
        self.reset()

    def reset(self):
        self.raw_steps = 15  # RLinf settling; its policy counter starts at zero.
        self.elapsed_steps = np.array([0])

    def step(self, actions=None, auto_reset=True):
        if (
            self.raw_steps >= self.cfg.init_params["horizon"]
            and not self.cfg.init_params["ignore_done"]
        ):
            raise ValueError("executing action in terminated episode")
        self.raw_steps += 1
        self.elapsed_steps += 1
        return (
            self.raw_steps,
            np.array([1.0]),
            np.array([False]),
            self.elapsed_steps >= 20,
            {},
        )

    def chunk_step(self, actions):
        return [
            self.step(actions[:, i], auto_reset=False) for i in range(actions.shape[1])
        ]


class Env(PolicyStepBudgetEnvMixin, FakeRLinf):
    pass


def test_reset_settling_does_not_shorten_twenty_policy_actions():
    env = Env()
    for i in range(20):
        _, _, _, truncated, _ = env.step()
        assert bool(truncated[0]) == (i == 19)
    assert env.raw_steps == 35 and env.elapsed_steps[0] == 20
    _, reward, _, truncated, _ = env.step()
    assert truncated[0] and reward[0] == 0 and env.raw_steps == 35
    env.reset()  # Reused persistent env gets a fresh complete budget.
    assert not env.step()[3][0] and env.elapsed_steps[0] == 1


def test_vla_chunk_is_clipped_to_remaining_native_actions():
    env = Env()
    for _ in range(17):
        env.step()
    result = env.chunk_step(np.zeros((1, 8, 7)))
    assert len(result) == 3 and result[-1][3][0]
    assert env.elapsed_steps[0] == 20 and env.raw_steps == 35


class FakeEpisode:
    def __init__(self, output, *, success=False):
        self.output, self.started, self.final_result = output, time.monotonic(), None
        self.config = {"robot": "libero", "cell": {"max_episode_steps": 20}}
        self.native = NS(truncated=False)
        self.toolkit = NS(primitives=NS(env=self.native))
        self.backend = NS(solved=lambda: success)
        self.calls = 0

        def execute(name, arguments):
            self.calls += 1
            if arguments.get("disconnect"):
                raise ConnectionError("simulator transport disconnected")
            self.native.truncated = arguments.get("exhaust", False)
            self.arm.finish = {"status": "failure"} if arguments.get("finish") else None
            return NS(result={"state": {"truncated": self.native.truncated}}, images=[])

        self.arm = NS(
            finish=None,
            turn_budget_exhausted=False,
            execute_tool=execute,
            get_tools_spec=lambda: [{"name": "python"}],
        )

    def snapshot(self, solved):
        return dict(environment_success=solved, finish=self.arm.finish, terminal=False)

    def finalize(self, reason="finished"):
        if self.final_result is None:
            self.final_result = dict(
                self.snapshot(self.backend.solved()), reason=reason, terminal=True
            )
            (self.output / "episode-result.json").write_text(
                json.dumps(self.final_result)
            )
        return self.final_result


class Episode(LiberoBudgetEpisodeMixin, FakeEpisode):
    pass


@pytest.mark.parametrize(
    "success,finish", [(False, False), (False, True), (True, False)]
)
def test_budget_is_terminal_audited_and_not_a_retryable_exception(
    tmp_path, success, finish
):
    ep = Episode(tmp_path, success=success)
    response = ep.execute("python", {"exhaust": True, "finish": finish})
    outcome = response["episode"]
    assert outcome["terminal"] and outcome["truncated"]
    assert outcome["terminated"] == success
    assert terminal_return(outcome) == (1 if success else -0.2 if finish else 0)
    if not success:
        assert outcome["reason"] == ACTION_BUDGET_REASON
        assert response["result"]["episode_done"]
    assert json.loads((tmp_path / "episode-result.json").read_text()) == outcome
    logged = json.loads((tmp_path / "tool-calls.jsonl").read_text())
    assert logged["episode"] == outcome
    # No more tool execution and no EpisodeUnavailable after normal termination.
    assert ep.execute("python", {})["episode"] == outcome
    assert ep.calls == 1


def test_transport_failure_still_propagates_to_existing_retry_path(tmp_path):
    ep = Episode(tmp_path)
    with pytest.raises(ConnectionError, match="transport disconnected"):
        ep.execute("python", {"disconnect": True})
    assert ep.final_result is None


def test_budget_refusal_is_not_penalized_as_broken_code():
    result = {
        "termination_reason": ACTION_BUDGET_REASON,
        "truncated": True,
        "exception": "AssertionError: env.step called after the episode signaled term/trunc",
        "primitive_calls": [{"tool": "move_to"}],
    }
    assert code_label([{"name": "python", "result": result}])["cost"] == 0
