"""Robot worker placement, validation admission and simulator group retries."""

import asyncio
import logging

import ray

from examples.taichu.libero.manager import LiberoWorkerPlacement
from verl.experimental.fully_async_policy.fully_async_rollouter import (
    FullyAsyncAgentLoopManager,
)
from verl.utils.ray_utils import auto_await

logger = logging.getLogger(__name__)


class RobotAsyncAgentLoopManager(FullyAsyncAgentLoopManager):
    def __init__(self, *args, **kwargs):
        from .manager import RobotAgentLoopWorker

        self.agent_loop_workers_class = ray.remote(RobotAgentLoopWorker)
        super().__init__(*args, **kwargs)

    async def _set_validation_priority(self, enabled, initial_counts=None):
        # Wait for every worker to acknowledge before submitting validation.
        results = await asyncio.gather(
            *(
                worker.set_validation_priority.remote(
                    enabled, initial_counts[i] if initial_counts is not None else None
                )
                for i, worker in enumerate(self.agent_loop_workers)
            ),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    @auto_await
    async def generate_sequences(self, prompts):
        if not prompts.meta_info.get("validate", False):
            return await super().generate_sequences(prompts)
        # Per-case validation dispatches index % workers, one initial RPC per
        # case. Legacy batched validation retains its existing round barrier.
        initial_counts = None
        if self.config.async_training.get("validation_per_sample_retry", False):
            count = len(self.agent_loop_workers)
            initial_counts = [
                len(prompts) // count + int(i < len(prompts) % count)
                for i in range(count)
            ]
        logger.warning(
            "%s validation priority enabled: each worker resumes training after its initial cases enter",
            self.robot_name,
        )
        try:
            await self._set_validation_priority(True, initial_counts)
            return await super().generate_sequences(prompts)
        finally:
            # Restore admission even if validation fails before its first RPC.
            await self._set_validation_priority(False)
            logger.warning(
                "%s validation priority disabled: queued training resumed",
                self.robot_name,
            )

    async def generate_sequences_single(self, prompts):
        from pyrualean.integrations.verl.session import EpisodeUnavailable

        retries = self.config.async_training.get("sim_group_retries", 1)
        for attempt in range(1 + retries):
            try:
                return await super().generate_sequences_single(prompts)
            except EpisodeUnavailable as error:
                logger.warning(
                    "%s group %s attempt %d/%d could not complete: %s",
                    self.robot_name,
                    prompts.non_tensor_batch["uid"][0],
                    attempt + 1,
                    retries + 1,
                    error,
                )
        return None


class LiberoAsyncAgentLoopManager(LiberoWorkerPlacement, RobotAsyncAgentLoopManager):
    pass
