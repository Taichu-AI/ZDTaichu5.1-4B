"""One action budget, counted after reset settling, across LIBERO adapters."""

import json
import time

ACTION_BUDGET_REASON = "action_budget_exhausted"


def configure_policy_step_budget(cfg):
    # RLinf counts policy actions from zero after its reset settling. Let its
    # max_episode_steps own truncation; robosuite's horizon also counts reset
    # actions and would otherwise expire 15 steps before RLinf's counter.
    cfg.init_params["ignore_done"] = True
    return cfg


class PolicyStepBudgetEnvMixin:
    def step(self, actions=None, auto_reset=True):
        if bool((self.elapsed_steps >= self.cfg.max_episode_steps).all()):
            obs, reward, terminated, truncated, info = self._policy_budget_last_step
            return obs, reward * 0, terminated, truncated | True, info
        result = super().step(actions, auto_reset=auto_reset)
        self._policy_budget_last_step = result
        return result

    def chunk_step(self, chunk_actions):
        # VLA chunks must not overshoot the limit inside RLinf's chunk loop.
        remaining = max(0, int((self.cfg.max_episode_steps - self.elapsed_steps).min()))
        return super().chunk_step(chunk_actions[:, : max(1, remaining)])


class LiberoBudgetEpisodeMixin:
    def _action_budget_exhausted(self):
        if self.config.get("robot", "libero") != "libero":
            return False
        primitives = getattr(self.toolkit, "primitives", None)
        if primitives is None:
            primitives = getattr(self.toolkit, "_primitives", None)
        return bool(getattr(getattr(primitives, "env", None), "truncated", False))

    def snapshot(self, solved):
        result = super().snapshot(solved)
        if self.config.get("robot", "libero") == "libero":
            truncated = self._action_budget_exhausted()
            result.update(
                terminated=bool(solved),
                truncated=truncated,
                action_budget_exhausted=truncated and not solved,
                action_step_limit=int(
                    self.config.get("cell", {}).get("max_episode_steps", 10000)
                ),
                reset_steps_counted=False,
            )
            if truncated and not solved:
                result.update(terminal=True, reason=ACTION_BUDGET_REASON)
        return result

    def finalize(self, reason="finished"):
        if self._action_budget_exhausted() and not self.backend.solved():
            reason = ACTION_BUDGET_REASON
        return super().finalize(reason)

    def execute(self, name, arguments):
        if self.config.get("robot", "libero") != "libero":
            return super().execute(name, arguments)
        if self.final_result is not None or self._action_budget_exhausted():
            # A normal budget boundary is an outcome, never a transport error.
            return dict(
                result={"error": "episode has ended", "episode_done": True},
                images=[],
                episode=self.final_result or self.finalize(),
            )
        if time.monotonic() - self.started >= float(self.config.get("budget_s", 1200)):
            return dict(
                result={"error": "episode timeout"},
                images=[],
                episode=self.finalize("timeout"),
            )
        if name not in {tool["name"] for tool in self.arm.get_tools_spec()}:
            raise ValueError(f"Unknown robot tool: {name}")
        result = self.arm.execute_tool(name, arguments)
        solved = bool(self.backend.solved())
        exhausted = self._action_budget_exhausted() and not solved
        terminal = (
            exhausted
            or self.arm.finish is not None
            or self.arm.turn_budget_exhausted
            or solved
        )
        reason = (
            ACTION_BUDGET_REASON
            if exhausted
            else "finish"
            if self.arm.finish
            else "budget_or_success"
        )
        episode = self.finalize(reason) if terminal else self.snapshot(solved)
        if exhausted:
            result.result.update(
                episode_done=True,
                truncated=True,
                termination_reason=ACTION_BUDGET_REASON,
            )
        import base64

        response = dict(
            result=result.result,
            images=[base64.b64encode(data).decode() for data in result.images],
            episode=episode,
        )
        with (self.output / "tool-calls.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    dict(name=name, arguments=arguments, **response), default=str
                )
                + "\n"
            )
        return response
