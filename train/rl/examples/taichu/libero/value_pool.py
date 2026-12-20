"""Job-owned global DSH pool; accept individual episodes before their group finishes."""

import asyncio
import json
import logging
import shutil
import time
from pathlib import Path
from uuid import uuid4
from weakref import WeakKeyDictionary

_REVIEW_SLOTS = WeakKeyDictionary()


def review_slots(concurrency):
    """Share fallback review concurrency within each agent worker's event loop."""
    loop = asyncio.get_running_loop()
    if loop not in _REVIEW_SLOTS:
        _REVIEW_SLOTS[loop] = asyncio.Semaphore(max(1, int(concurrency)))
    return _REVIEW_SLOTS[loop]


async def review_pending(item):
    config = dict(item["config"] or {})
    from examples.taichu.libero.robot_critic import review_episode

    for key in ("max_concurrent", "pool_max_concurrent", "node_bin_dir"):
        config.pop(key, None)
    review = Path(item["review_dir"])
    report = await review_episode(
        str(review / "task"),
        episode_id=review.parents[1].name,
        n_turns=len(item["indices"]),
        log_dir=str(review),
        **config,
    )
    if item.get("compact_artifacts"):
        await asyncio.to_thread(cleanup_review, review)
    return report


def cleanup_review(review):
    """Only the completed review owns this task and its private DSH homes."""
    try:
        if review.is_symlink() or not (review / "value-report.json").is_file():
            return
        for path in review.iterdir():
            is_home = (
                path.name.startswith("value-home-")
                and path.name.removeprefix("value-home-").isdigit()
            )
            if path.name == "task" or is_home:
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
    except OSError:
        logging.getLogger(__name__).warning(
            "Could not clean review %s", review, exc_info=True
        )


class ValueReviewPool:
    """Ray async actor. Only small evidence descriptors and score reports cross RPC."""

    def __init__(self, concurrency):
        if concurrency < 1:
            raise ValueError("DSH pool concurrency must be positive")
        self.concurrency = concurrency
        self.semaphore = asyncio.Semaphore(concurrency)

    async def ready(self):
        return self.concurrency

    async def score(self, item):
        queued = time.time()
        async with self.semaphore:
            started = time.time()
            report = await review_pending(item)
            completed = time.time()
        queue_s = max(0.0, started - item.get("submitted_at", queued))
        timing = dict(
            submitted_at=item.get("submitted_at", queued),
            started_at=started,
            completed_at=completed,
            queue_s=queue_s,
            wall_s=report["wall_s"],
            pool_concurrency=self.concurrency,
        )
        (Path(item["review_dir"]) / "value-timing.json").write_text(
            json.dumps(timing) + "\n"
        )
        return dict(report=report, queue_s=queue_s)


async def create_value_pool(config):
    """Create before AgentLoop workers receive config; lifetime follows the Ray job."""
    import ray
    from omegaconf import OmegaConf

    options = config.async_training
    if not options.get("robot_early_value_scoring", False) or not options.get(
        "async_rollout_postprocess", False
    ):
        return None
    concurrency = int(options.get("robot_value_pool_concurrency", 64))
    name = "robot-value-" + uuid4().hex
    pool = (
        ray.remote(ValueReviewPool)
        .options(
            name=name,
            num_cpus=1,
            max_concurrency=4096,
        )
        .remote(concurrency)
    )
    await pool.ready.remote()
    OmegaConf.update(
        config, "async_training.robot_value_pool_name", name, force_add=True
    )
    print(
        f"[Robot value pool] early per-episode scoring; global concurrency={concurrency}",
        flush=True,
    )
    return pool


def submit_early_review(meta, pool_name):
    import ray

    item = dict(meta["robot_value_pending"])
    item["submitted_at"] = time.time()
    # Keep the ObjectRef nested: returning the episode must not await its score.
    item["score_ref"] = ray.get_actor(pool_name).score.remote(dict(item))
    meta["robot_value_pending"] = item
    meta["robot_value_early_submitted"] = 1
