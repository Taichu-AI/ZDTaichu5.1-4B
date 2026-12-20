"""Difficulty quotas, historical priors, fresh-only outcomes and checkpoint migration."""

import copy
import json
from collections import Counter
from types import SimpleNamespace

import pytest

from verl.experimental.fully_async_policy.difficulty_sampling import (
    DifficultyStarts,
    semantics,
)


def test_robotwin_history_root_pools_task_prior_excludes_evaluation_and_updates_native(
    tmp_path,
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    run = tmp_path / "old-run"
    (run / "data").mkdir(parents=True)

    def robot(seed, task="click_bell"):
        return dict(
            robot="robotwin", cell=dict(suite="demo_randomized", task=task, seed=seed)
        )

    pq.write_table(
        pa.Table.from_pylist(
            [dict(extra_info=dict(robot_episode=robot(seed))) for seed in [1, 2]]
        ),
        run / "data/train.parquet",
    )

    def receipt(name, seed, success):
        path = run / "episodes" / name
        path.mkdir(parents=True)
        (path / "episode-config.json").write_text(json.dumps(robot(seed)))
        (path / "episode-result.json").write_text(
            json.dumps(dict(environment_success=success))
        )
        return path

    receipt("episode-ok", 1, True)
    receipt("episode-fail", 2, False)
    receipt("episode-heldout", 100000, True)
    sampler = DifficultyStarts(
        [("robotwin", "demo_randomized", "click_bell", seed) for seed in [9, 10]]
    )
    report = sampler.bootstrap([tmp_path], [], task_prior=True)
    assert report["accepted"] == 2
    assert report["tasks_with_history"] == 1
    assert sampler.estimate(0) == sampler.estimate(1) == 0.5
    assert all(st["count"] == 0 for st in sampler.stats)
    fresh = receipt("episode-fresh", 9, True)
    batch = SimpleNamespace(
        non_tensor_batch=dict(
            robot_output=[str(fresh)], robot_episode=[dict(environment_success=True)]
        )
    )
    sampler.update_from_batch(batch, dict(bucket="middle"))
    assert sampler.stats[0]["ever"]
    assert sampler.estimate(0) > sampler.estimate(1)


def keys(n=8):
    return [("libero", "libero_spatial", 0, i + 1000) for i in range(n)]


def test_quotas_no_duplicate_and_checkpoint_rng():
    sampler = DifficultyStarts(keys(320))
    for i, st in enumerate(sampler.stats):
        st.update(
            trials=32.0,
            success=32.0 if i < 80 else (16.0 if i < 160 else 0.0),
            count=100,
            ever=i < 240,
        )
    indices, buckets = [], []
    for _ in range(64):
        indices.append(sampler.next_index())
        buckets.append(sampler.last_draw["bucket"])
    assert len(set(indices)) == 64
    assert Counter(buckets) == dict(
        easy=8, middle=40, hard_recovery=4, hard_unseen=4, explore=8
    )
    assert sampler.fallbacks == 0
    for _ in range(7):
        sampler.next_index()
    clone = DifficultyStarts(keys(320))
    clone.load_state_dict(sampler.state_dict())
    assert [sampler.next_index() for _ in range(80)] == [
        clone.next_index() for _ in range(80)
    ]


def test_task_prior_initializes_unseen_starts_and_all_rates_exported(tmp_path):
    sampler = DifficultyStarts(keys())
    for i in range(12):
        assert sampler.observe(keys()[0], True, f"success-{i}")
    assert sampler.estimate(1) > 0.8
    assert sampler.estimate(0) > sampler.estimate(1)
    assert not sampler.observe(keys()[0], True, "success-0")
    sampler.write_initial_rates(tmp_path / "rates.json")
    rows = json.loads((tmp_path / "rates.json").read_text())["starts"]
    assert len(rows) == 8
    assert rows[0]["source"] == "start+task"
    assert all(row["source"] == "task" for row in rows[1:])
    assert all(0 <= row["initial_success_rate"] <= 1 for row in rows)


def write_episode(root, name, ep, seed, success, **extra):
    folder = root / "episodes" / name
    folder.mkdir(parents=True)
    (folder / "episode-config.json").write_text(json.dumps(ep))
    (folder / "start-state.json").write_text(
        json.dumps(dict(suite="libero_spatial", task=0, seed=seed, source="start_bank"))
    )
    (folder / "episode-result.json").write_text(
        json.dumps(dict(environment_success=success, **extra))
    )
    return folder


def test_historical_import_excludes_validation_unknown_and_vla_mismatch(tmp_path):
    sampler = DifficultyStarts(keys())
    ep = dict(robot="libero", primitives="no-vla", boot_options={"no_vla": True})
    write_episode(tmp_path, "episode-ok", ep, 1000, True)
    # A training batch may replace this failure with a success; use the native receipt.
    write_episode(tmp_path, "episode-fail", ep, 1001, False, robot_return=1.0)
    write_episode(
        tmp_path, "episode-oom", ep, 1002, False, environment_state_confirmed=False
    )
    write_episode(tmp_path, "episode-vla", dict(ep, primitives="full"), 1003, True)
    val = write_episode(tmp_path, "episode-pro", ep, 1004, True)
    (val / "start-state.json").write_text(
        json.dumps(
            dict(suite="libero_spatial", task=0, seed=1004, source="official_test")
        )
    )
    report = sampler.bootstrap([tmp_path, tmp_path], [semantics(ep)])
    assert report["accepted"] == 2
    assert report["starts_with_history"] == 2
    assert report["rejected"] == dict(
        unconfirmed_or_validation=2, different_start_or_environment=1
    )
    assert sampler.stats[0]["ever"]
    assert not sampler.stats[1]["ever"]
    assert sampler.estimate(0) > sampler.estimate(1)


def test_native_observation_precedes_replay_and_ignores_unconfirmed_state(tmp_path):
    sampler = DifficultyStarts(keys())
    ep = dict(robot="libero")
    roots = [write_episode(tmp_path, f"episode-{i}", ep, 1000, False) for i in range(4)]
    batch = SimpleNamespace(
        non_tensor_batch=dict(
            robot_output=roots,
            robot_episode=[dict(environment_success=False)] * 3
            + [dict(environment_success=False, environment_state_confirmed=False)],
        )
    )
    tag = dict(bucket="middle")
    sampler.update_from_batch(batch, tag)
    assert sampler.stats[0]["count"] == 3
    before = copy.deepcopy(sampler.stats)
    # Replaying must not feed observations back into the sampler; even an accidental
    # duplicate group callback is idempotent for the same original episode IDs.
    sampler.update_from_batch(batch, tag)
    assert sampler.stats == before


def test_small_bank_fallback_migration_and_config_identity():
    sampler = DifficultyStarts(keys(2))
    assert len({sampler.next_index() for _ in range(2)}) == 2
    assert sampler.next_index() in (0, 1)
    assert sampler.fallbacks > 0
    sampler.observe(keys()[0], True, "old-success")
    sampler.load_state_dict(dict(schema="robot-pyrua/v1"))
    assert sampler.stats[0]["ever"]
    changed = DifficultyStarts(keys(2), low=0.1, fingerprint={"budget_s": 3600})
    changed.load_state_dict(sampler.state_dict())
    assert changed.stats == sampler.stats
    assert changed.rng.getstate() == sampler.rng.getstate()
    with pytest.raises(ValueError, match="ratios"):
        DifficultyStarts(keys(), ratios=(1, 1, 1, 1, 1))


def test_rollouter_observes_native_group_before_postprocessing(tmp_path):
    import ast
    import asyncio
    from pathlib import Path

    import numpy as np
    import torch
    from tensordict import TensorDict

    from verl import DataProto

    path = (
        Path(__file__).resolve().parents[2]
        / "verl/experimental/fully_async_policy/fully_async_rollouter.py"
    )
    tree = ast.parse(path.read_text())
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "FullyAsyncRollouter"
    )
    fn = next(
        n
        for n in cls.body
        if isinstance(n, ast.AsyncFunctionDef)
        and n.name == "_process_single_sample_streaming"
    )
    env = dict(np=np, RolloutSample=SimpleNamespace)
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])),
            str(path),
            "exec",
        ),
        env,
    )
    sampler = DifficultyStarts(keys())
    roots = [
        write_episode(tmp_path, f"episode-{i}", dict(robot="libero"), 1000, False)
        for i in range(4)
    ]
    meta = dict(
        robot_output=np.array([str(p) for p in roots], dtype=object),
        robot_episode=np.array(
            [dict(environment_success=False) for _ in roots], dtype=object
        ),
    )
    result = DataProto(
        batch=TensorDict({"x": torch.zeros(4, 1)}, batch_size=[4]),
        non_tensor_batch=meta,
    )
    tag = dict(bucket="middle", p=0.5)
    finalized = []

    async def generate(batch):
        return result

    async def finalize(sample):
        assert sampler.stats[0]["count"] == 4
        assert not sampler.stats[0]["ever"]
        assert (
            sample.full_batch.non_tensor_batch["difficulty_bucket"].tolist()
            == ["middle"] * 4
        )
        # Mimic DSH/replay later changing the training batch's reward.
        sample.full_batch.non_tensor_batch["robot_episode"][3] = dict(
            environment_success=True
        )
        finalized.append(True)

    owner = SimpleNamespace(
        config=None,
        async_postprocess=False,
        difficulty_sampler=sampler,
        _difficulty_sample_tags={"sample": tag},
        async_rollout_manager=SimpleNamespace(generate_sequences_single=generate),
        _finalize_and_publish_sample=finalize,
    )
    asyncio.run(
        env[fn.name](owner, SimpleNamespace(full_batch=result, sample_id="sample"))
    )
    assert finalized == [True]
    assert (
        sampler.stats[0]["success"] == 0
    )  # Replay cannot turn the observed 0/4 into 1/4.
    assert not owner._difficulty_sample_tags
