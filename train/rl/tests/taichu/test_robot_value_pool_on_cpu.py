"""Early episode scoring and the complete-group publication barrier."""

import asyncio
import json
from types import SimpleNamespace as NS

import numpy as np

from examples.taichu.libero import value_pool


def pending(path, index):
    path.mkdir()
    return dict(review_dir=str(path), indices=[1, 2], config={}, tag=index)


def test_pool_bounds_concurrency_and_persists_queue_time(tmp_path, monkeypatch):
    async def run():
        active = peak = 0

        async def review(item):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1
            return dict(values=[0.2, 0.8], zero_fallback=False, wall_s=0.02)

        monkeypatch.setattr(value_pool, "review_pending", review)
        pool = value_pool.ValueReviewPool(2)
        results = await asyncio.gather(
            *(pool.score(pending(tmp_path / str(i), i)) for i in range(6))
        )
        assert peak == 2
        assert results[-1]["queue_s"] >= 0.02
        assert len(list(tmp_path.glob("*/value-timing.json"))) == 6
        assert (
            json.loads((tmp_path / "5/value-timing.json").read_text())[
                "pool_concurrency"
            ]
            == 2
        )

    asyncio.run(run())


def test_fast_episode_scores_before_sibling_finishes_and_group_waits(
    tmp_path, monkeypatch
):
    import ray

    from examples.taichu.libero.robot_critic import finalize_group_async

    async def run():
        started, release = asyncio.Event(), asyncio.Event()
        events = []

        async def review(item):
            events.append(("score", item["tag"]))
            started.set()
            await release.wait()
            return dict(values=[0.2, 0.8], zero_fallback=False, wall_s=0.01)

        monkeypatch.setattr(value_pool, "review_pending", review)
        pool = value_pool.ValueReviewPool(2)
        actor = NS(score=NS(remote=lambda item: asyncio.create_task(pool.score(item))))
        monkeypatch.setattr(ray, "get_actor", lambda name: actor)

        async def episode(i):
            if i:
                await started.wait()
                assert ("score", 0) in events
            meta = dict(robot_value_pending=pending(tmp_path / str(i), i))
            value_pool.submit_early_review(meta, "pool")
            events.append(("episode_done", i))
            return meta["robot_value_pending"]

        items = await asyncio.gather(episode(0), episode(1))
        assert events.index(("score", 0)) < events.index(("episode_done", 1))
        meta = dict(robot_value_pending=np.array(items, dtype=object))
        for key in (
            "robot_values",
            "robot_value_fallback",
            "robot_value_queue_s",
            "robot_value_review_s",
            "robot_value_join_wait_s",
        ):
            array = np.empty(2, dtype=object)
            array[:] = None
            meta[key] = array
        group = NS(non_tensor_batch=meta, meta_info={"metrics": [{}, {}]})
        finishing = asyncio.create_task(finalize_group_async(group))
        await asyncio.sleep(0.01)
        assert not finishing.done()  # No incomplete/unscored group can publish.
        release.set()
        await finishing
        assert list(meta["robot_values"]) == [[0.2, 0.8], [0.2, 0.8]]
        assert list(meta["robot_value_fallback"]) == [0, 0]

    asyncio.run(run())


def test_disabled_critic_does_not_create_pool():
    class Options(dict):
        __getattr__ = dict.__getitem__

    config = NS(
        async_training=Options(
            robot_early_value_scoring=True, async_rollout_postprocess=False
        )
    )
    assert asyncio.run(value_pool.create_value_pool(config)) is None


def test_review_pending_uses_single_value_critic(tmp_path, monkeypatch):
    import asyncio

    from examples.taichu.libero import robot_critic, value_pool

    observed = []

    async def review(task, **kwargs):
        observed.append((task, kwargs))
        return {"values": [0.2, 0.8], "zero_fallback": False}

    monkeypatch.setattr(robot_critic, "review_episode", review)
    directory = tmp_path / "episode-a" / "dsh" / "review-a"
    item = {"config": {}, "review_dir": str(directory), "indices": [1, 2]}
    result = asyncio.run(value_pool.review_pending(item))
    assert result["values"] == [0.2, 0.8]
    assert observed[0][1]["episode_id"] == "episode-a"
    assert observed[0][1]["n_turns"] == 2
    assert len(observed) == 1
