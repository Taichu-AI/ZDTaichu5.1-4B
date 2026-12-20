"""Retry failed validation RPCs without treating infrastructure errors as scores."""

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

logger = logging.getLogger(__name__)


async def generate_validation_samples(workers, prompts, *, retries, retry_delay_s, failure_dir, retry_parallelism=1):
    """Keep completed cases and retry only infrastructure failures on proven workers.

    A completed case proves that its worker can run this validation environment.
    Assign a retry only when a worker slot is free. A newly healthy worker
    can then take waiting cases instead of queuing behind the first success.
    """
    import ray

    if retries < 0 or retry_delay_s < 0 or not workers:
        raise ValueError("Validation requires workers and nonnegative retry settings")
    changed = asyncio.Condition()
    healthy = set()
    last_success = [0.0] * len(workers)
    remaining_initial = len(prompts)
    loads = [0] * len(workers)
    if retry_parallelism < 1:
        raise ValueError("retry_parallelism must be positive")
    retry_load = [0] * len(workers)
    active_refs = set()

    def record(index, worker, attempt, error):
        directory = Path(failure_dir)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "sample-infra-failures.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(
                timestamp=datetime.now(timezone.utc).isoformat(),
                step=prompts.meta_info.get("global_steps"), sample_index=index,
                worker=worker, attempt=attempt + 1, error=str(error)[-4000:],
            ), ensure_ascii=False) + "\n")

    async def submit(index, worker, warm):
        sample = prompts[index:index + 1]
        if warm:
            sample.meta_info = {**sample.meta_info, "__validation_warm_retry__": True}
        ref = workers[worker].generate_sequences.remote(sample)
        active_refs.add(ref)
        loads[worker] += 1
        try:
            return await ref
        except asyncio.CancelledError:
            ray.cancel(ref, force=False)
            await asyncio.gather(ref, return_exceptions=True)
            raise
        finally:
            loads[worker] -= 1
            active_refs.discard(ref)

    async def run(index):
        nonlocal remaining_initial
        worker = index % len(workers)
        visited = {worker}
        try:
            result = await submit(index, worker, False)
        except Exception as error:
            if not is_validation_infrastructure_error(error):
                raise
            last_error = error
            record(index, worker, 0, error)
        else:
            async with changed:
                healthy.add(worker)
                last_success[worker] = monotonic()
            return result
        finally:
            async with changed:
                remaining_initial -= 1
                changed.notify_all()

        for attempt in range(retries):
            if retry_delay_s:
                await asyncio.sleep(retry_delay_s)
            async with changed:
                while True:
                    candidates = healthy - visited
                    available = [w for w in candidates if retry_load[w] < retry_parallelism]
                    if available:
                        worker = min(available, key=lambda w: (retry_load[w], loads[w], -last_success[w], w))
                        retry_load[worker] += 1
                        visited.add(worker)
                        break
                    if not candidates and remaining_initial == 0:
                        return last_error
                    await changed.wait()
            try:
                logger.warning("Retrying validation case %s on worker %s (retry %s/%s)",
                               index, worker, attempt + 1, retries)
                return await submit(index, worker, True)
            except Exception as error:
                if not is_validation_infrastructure_error(error):
                    raise
                last_error = error
                record(index, worker, attempt + 1, error)
            finally:
                async with changed:
                    retry_load[worker] -= 1
                    changed.notify_all()
        return last_error

    tasks = [asyncio.create_task(run(index)) for index in range(len(prompts))]
    try:
        outputs = await asyncio.gather(*tasks)
    except BaseException:
        # Programming errors/cancellation still abort the call and drain RPCs.
        refs = list(active_refs)
        for ref in refs:
            ray.cancel(ref, force=False)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.gather(*refs, return_exceptions=True)
        raise
    errors = [output for output in outputs if isinstance(output, BaseException)]
    if errors:
        raise TimeoutError(f"{len(errors)}/{len(outputs)} validation cases unavailable after per-case retries") from errors[0]
    return outputs


def is_validation_infrastructure_error(error):
    from pyrualean.integrations.verl.session import EpisodeUnavailable
    from ray import exceptions as ray_errors

    infrastructure_types = (
        EpisodeUnavailable, TimeoutError, ConnectionError,
        ray_errors.ActorDiedError, ray_errors.WorkerCrashedError,
        ray_errors.ObjectLostError, ray_errors.OutOfMemoryError,
    )
    pending, seen = [error], set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, infrastructure_types):
            return True
        for key in ("cause", "__cause__", "__context__"):
            nested = getattr(current, key, None)
            if isinstance(nested, BaseException):
                pending.append(nested)
    return False


async def validate_with_retry(rollouter, *, step, retries, retry_delay_s, continue_on_error, failure_dir):
    if retries < 0 or retry_delay_s < 0:
        raise ValueError("Validation retries and delay must be nonnegative")
    started = monotonic()
    for attempt in range(retries + 1):
        try:
            metrics = await rollouter.do_validate.remote()
        except Exception as error:
            # Cancellation and programming/configuration errors must not be hidden.
            if not is_validation_infrastructure_error(error):
                raise
            retry = attempt < retries
            directory = Path(failure_dir)
            directory.mkdir(parents=True, exist_ok=True)
            record = dict(
                timestamp=datetime.now(timezone.utc).isoformat(), step=step,
                attempt=attempt + 1, will_retry=retry, error_type=type(error).__name__,
                error=str(error)[-4000:],
            )
            with (directory / "infra-failures.jsonl").open("a") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            logger.warning("Validation round %s attempt %s/%s failed: %s", step, attempt + 1, retries + 1, error)
            if retry:
                await asyncio.sleep(retry_delay_s)
                continue
            if not continue_on_error:
                raise
            # No reward/accuracy is fabricated for an incomplete validation set.
            return {
                "val-status/failed": 1, "val-status/attempts": attempt + 1,
                "val-status/infra_errors": attempt + 1,
                "val-status/total_time_s": monotonic() - started,
            }
        return {
            **metrics, "val-status/failed": 0, "val-status/attempts": attempt + 1,
            "val-status/infra_errors": attempt,
            "val-status/total_time_s": monotonic() - started,
        }
