"""Success replacement, persistent identity, real token credit and ratio masks."""

import copy
import json
import os

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from verl import DataProto
from verl.experimental.fully_async_policy.robot_training import actor_view
from verl.experimental.fully_async_policy.success_replay import SuccessReplay
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla
from verl.trainer.ppo.robot_policy import AlignmentState, prepare_batch
from verl.workers.config import ActorConfig


def objects(items):
    result = np.empty(len(items), dtype=object)
    result[:] = items
    return result


def group(tmp_path, tag, success=False, seed=1000, created=100):
    roots = []
    for i in range(4):
        root = tmp_path / f"{tag}-{i}"
        root.mkdir()
        (root / "start-state.json").write_text(
            json.dumps(
                dict(
                    suite="libero_10",
                    task=9,
                    seed=seed,
                    source="start_bank",
                    sha256="bank",
                )
            )
        )
        (root / "episode-config.json").write_text(json.dumps(dict(robot="libero")))
        os.utime(root / "start-state.json", ns=(created + i, created + i))
        roots.append(str(root))
    requests = []
    for start, end in [(0, 2), (3, 5)]:
        requests.append(
            dict(
                request_index=len(requests) + 1,
                start=start,
                end=end,
                prompt_token_ids=[10, 11, 12, 13, 14, 15, 16][: 2 + start],
                token_ids=[12, 13, 14, 15, 16][start:end],
                sampled_logprobs=[-3.0, -3.0],
                token_versions=[0, 0],
                standard_xml=True,
                calls=[dict(name="python", result=dict(ok=True, cell=1))],
            )
        )
    native = [success, False, False, False]
    return DataProto(
        batch=TensorDict(
            dict(
                input_ids=torch.tensor([[10, 11, 12, 13, 14, 15, 16]] * 4),
                prompts=torch.tensor([[10, 11]] * 4),
                responses=torch.tensor([[12, 13, 14, 15, 16]] * 4),
                attention_mask=torch.ones(4, 7, dtype=torch.long),
                position_ids=torch.arange(7).expand(4, -1),
                response_mask=torch.tensor([[1, 1, 0, 1, 1]] * 4),
                rollout_log_probs=torch.tensor([[-3.0, -3.0, 0.0, -3.0, -3.0]] * 4),
            ),
            batch_size=[4],
        ),
        non_tensor_batch=dict(
            uid=objects([tag] * 4),
            robot_output=objects(roots),
            robot_episode=objects([dict(environment_success=s) for s in native]),
            robot_return=np.array(native, dtype=float),
            robot_requests=objects([copy.deepcopy(requests) for _ in range(4)]),
            robot_values=objects([[0.0, 0.0] for _ in range(4)]),
            robot_value_fallback=np.zeros(4),
            multi_modal_inputs=objects(
                [dict(pixels=torch.tensor([i + created])) for i in range(4)]
            ),
        ),
        meta_info=dict(
            metrics=[
                dict(generate_sequences=i, tool_calls=0, compute_score=0)
                for i in range(4)
            ]
        ),
    )


def store(tmp_path):
    return SuccessReplay(
        tmp_path / "cache",
        "fingerprint",
        [("libero", "libero_10", 9, s) for s in [1000, 1001]],
    )


def test_robotwin_named_tasks_replay_without_start_bank_and_reject_heldout_seed(
    tmp_path,
):
    def robotwin_group(tag, success=False, seed=200000):
        g = group(tmp_path, tag, success, seed=seed)
        for root in g.non_tensor_batch["robot_output"]:
            from pathlib import Path

            path = Path(root)
            (path / "start-state.json").unlink()
            (path / "episode-config.json").write_text(
                json.dumps(
                    dict(
                        robot="robotwin",
                        cell=dict(
                            suite="demo_randomized", task="click_bell", seed=seed
                        ),
                    )
                )
            )
        return g

    cache = SuccessReplay(
        tmp_path / "robotwin-cache",
        "old",
        [("robotwin", "demo_randomized", "click_bell", 200000)],
    )
    cache.process(robotwin_group("success", True))
    resumed = SuccessReplay(cache.directory, "changed-budget", cache.starts)
    failed = resumed.process(robotwin_group("failed"))
    assert failed.non_tensor_batch["robot_replay"].tolist() == [
        False,
        False,
        False,
        True,
    ]
    with pytest.raises(ValueError, match="non-training"):
        resumed.process(robotwin_group("heldout", True, seed=100000))


def test_replaces_one_failure_after_restart_preserving_original_carrier(tmp_path):
    cache = store(tmp_path)
    successful = group(tmp_path, "success", True)
    original = copy.deepcopy(successful)
    cache.process(successful)
    cache = store(tmp_path)  # Persistent index/carrier, no in-memory success required.
    failed = group(tmp_path, "failed", created=200)
    fresh_times = copy.deepcopy(failed.meta_info["metrics"])
    replacement_path = failed.non_tensor_batch["robot_output"][3]
    cache.process(failed)
    meta = failed.non_tensor_batch
    assert len(failed) == 4
    assert list(meta["uid"]) == ["failed"] * 4
    assert list(meta["robot_return"]) == [0, 0, 0, 1]
    assert list(meta["robot_fresh_return"]) == [0, 0, 0, 0]
    assert not meta["robot_fresh_success"].any()
    assert list(meta["robot_replay"]) == [False, False, False, True]
    assert meta["robot_replay_replaced_episode"][3] == replacement_path
    assert meta["robot_output"][3] == original.non_tensor_batch["robot_output"][0]
    assert meta["robot_requests"][3] == original.non_tensor_batch["robot_requests"][0]
    assert torch.equal(
        meta["multi_modal_inputs"][3]["pixels"],
        original.non_tensor_batch["multi_modal_inputs"][0]["pixels"],
    )
    assert failed.meta_info["metrics"] == fresh_times
    assert next(iter(cache.index.values()))["replays"] == 1
    for key in failed.batch.keys():
        assert torch.equal(failed.batch[key][3], original.batch[key][0])


def test_replay_preserves_fresh_outcome_rates_for_new_policy(tmp_path):
    cache = store(tmp_path)
    success = group(tmp_path, "outcome-success", True)
    success.non_tensor_batch["robot_outcome"] = objects(
        ["success", "early_stop", "early_stop", "early_stop"]
    )
    cache.process(success)
    failed = group(tmp_path, "outcome-failure", created=200)
    failed.non_tensor_batch["robot_outcome"] = objects(["early_stop"] * 4)
    cache.process(failed)
    assert list(failed.non_tensor_batch["robot_fresh_outcome"]) == ["early_stop"] * 4
    assert failed.non_tensor_batch["robot_outcome"][3] == "success"


def test_latest_success_no_cross_seed_and_no_replacement_of_mixed_group(tmp_path):
    cache = store(tmp_path)
    cache.process(group(tmp_path, "new", True, created=300))
    cache.process(group(tmp_path, "old-completed-late", True, created=100))
    failed = cache.process(group(tmp_path, "failed", created=400))
    assert failed.non_tensor_batch["robot_output"][3].endswith("new-0")
    miss = cache.process(group(tmp_path, "other-seed", seed=1001))
    assert not miss.non_tensor_batch["robot_replay"].any()
    mixed = cache.process(group(tmp_path, "mixed", True, created=500))
    assert not mixed.non_tensor_batch["robot_replay"].any()
    assert next(iter(cache.index.values()))["episode"].endswith("mixed-0")
    assert len(list((tmp_path / "cache").glob("*.pkl"))) == 1


def test_replay_accepts_ray_readonly_metadata_without_mutating_shared_buffers(tmp_path):
    cache = store(tmp_path)
    cache.process(group(tmp_path, "success", True))
    failed = group(tmp_path, "failed", created=200)
    shared = dict(failed.non_tensor_batch)
    for array in shared.values():
        array.setflags(write=False)
    original_path = shared["robot_output"][3]
    result = cache.process(failed)
    assert result.non_tensor_batch["robot_replay"].tolist() == [
        False,
        False,
        False,
        True,
    ]
    assert result.non_tensor_batch["robot_return"].tolist() == [0, 0, 0, 1]
    assert shared["robot_return"].tolist() == [0, 0, 0, 0]
    assert shared["robot_output"][3] == original_path
    assert result.non_tensor_batch["robot_output"][3].endswith("success-0")
    assert result.non_tensor_batch["robot_return"].flags.writeable
    assert next(iter(cache.index.values()))["replays"] == 1


def test_rejects_incomplete_validation_and_skips_bad_file(tmp_path):
    cache = store(tmp_path)
    g = group(tmp_path, "valid", True)
    with pytest.raises(ValueError, match="complete"):
        cache.process(g[:3])
    with pytest.raises(ValueError, match="non-training"):
        cache.process(group(tmp_path, "validation", True, seed=11))
    cache.process(g)
    reopened = SuccessReplay(tmp_path / "cache", "different-model", cache.starts)
    replayed = reopened.process(group(tmp_path, "changed-config-failed"))
    assert replayed.non_tensor_batch["robot_replay"].sum() == 1
    next((tmp_path / "cache").glob("*.pkl")).write_bytes(b"corrupt")
    result = cache.process(group(tmp_path, "failed"))
    assert not result.non_tensor_batch["robot_replay"].any()


@pytest.mark.parametrize("unknown", [False, True])
def test_only_verified_success_replay_bypasses_age_mask_and_uses_ppo_clipping(
    tmp_path, unknown
):
    cache = store(tmp_path)
    successful = group(tmp_path, "success", True)
    if unknown:
        for q in successful.non_tensor_batch["robot_requests"][0]:
            q["token_versions"] = [None, None]
    cache.process(successful)
    failed = cache.process(group(tmp_path, "failed"))
    batch, signal, metrics = prepare_batch(
        failed, AlignmentState(), 100, max_requests=8
    )
    mask = batch.batch["response_mask"].bool()
    credit = batch.batch["robot_credit"]
    assert credit[:3].sum() == 0
    assert credit[3][mask[3]].eq(1).all()
    assert batch.batch["advantages"][3][mask[3]].gt(0).all()
    assert signal and metrics["replay/credit_bypassed_tokens"] == 4
    # Positive replay advantages saturate at the official PPO upper clip bound.
    shape = mask.shape
    lp = torch.full(shape, -0.1, requires_grad=True)
    view = actor_view(batch, {}, {})
    config = ActorConfig(strategy="megatron", rollout_n=4, use_dynamic_bsz=True)
    loss, stats = compute_policy_loss_vanilla(
        view.batch["old_log_probs"],
        lp,
        view.batch["advantages"],
        view.batch["response_mask"],
        loss_agg_mode="seq-mean-token-mean",
        config=config,
        rollout_is_weights=view.batch["rollout_is_weights"],
    )
    loss.backward()
    assert stats["actor/pg_clipfrac"] == 1
    assert lp.grad.eq(0).all()


def test_unverified_replay_cannot_bypass_credit(tmp_path):
    failed = group(tmp_path, "failed")
    failed.non_tensor_batch["robot_replay"] = np.ones(4, dtype=bool)
    failed.non_tensor_batch["robot_replay_source"] = objects(["fake"] * 4)
    with pytest.raises(ValueError, match="verified"):
        prepare_batch(failed, AlignmentState(), 100)


def test_dashboard_reports_fresh_success_and_effective_training_success_separately(
    tmp_path,
):
    from verl.experimental.fully_async_policy.robot_metrics import collect_metrics

    cache = store(tmp_path)
    cache.process(group(tmp_path, "success", True))
    failed = cache.process(group(tmp_path, "failed"))
    batch, _, _ = prepare_batch(failed, AlignmentState(), 100)
    metrics = collect_metrics(batch, {"step": 10.0, "gen": 6.0, "update_actor": 3.0}, 2)
    assert metrics["reward/success_rate"] == 0.0
    assert metrics["replay/training_success_rate"] == 0.25
    assert metrics["replay/trajectories"] == 1
    assert metrics["replay/replaced_groups"] == metrics["replay/all_failed_groups"] == 1
    assert metrics["replay/hit_rate"] == 1
    assert metrics["replay/fresh_return_mean"] == 0
    assert metrics["perf/generated_tokens"] == 16


def test_runtime_config_builds_a_persistent_training_only_store(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from omegaconf import OmegaConf

    agent_path = tmp_path / "agents.yaml"
    OmegaConf.save(
        OmegaConf.create(
            [
                dict(
                    episode_config=dict(
                        robot="libero",
                        cell=dict(max_episode_steps=1200),
                        boot_options=dict(no_vla=False),
                    ),
                    value_critic=None,
                )
            ]
        ),
        agent_path,
    )
    data_path = tmp_path / "train.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                dict(
                    extra_info=dict(
                        robot_episode=dict(
                            robot="libero",
                            cell=dict(suite="libero_10", task=9, seed=1000),
                        )
                    )
                )
            ]
        ),
        data_path,
    )
    config = OmegaConf.create(
        dict(
            algorithm=dict(
                adv_estimator="robot_llm_gae", robot_value_critic_enable=False
            ),
            async_training=dict(
                success_replay_enable=True, success_replay_dir=str(tmp_path / "store")
            ),
            trainer=dict(default_local_dir=str(tmp_path / "checkpoints")),
            data=dict(train_files=[str(data_path)]),
            actor_rollout_ref=dict(
                model=dict(path="sft"),
                rollout=dict(n=4, agent=dict(agent_loop_config_path=str(agent_path))),
            ),
        )
    )
    cache = SuccessReplay.from_config(config)
    cache.process(group(tmp_path, "success", True))
    assert len(SuccessReplay.from_config(config).index) == 1
    config.actor_rollout_ref.model.path = "different-sft"
    assert len(SuccessReplay.from_config(config).index) == 1
    config.async_training.success_replay_enable = False
    assert SuccessReplay.from_config(config) is None


def test_fresh_success_stays_age_masked_and_future_replay_is_not_exempt(tmp_path):
    fresh = group(tmp_path, "fresh", True)
    batch, _, _ = prepare_batch(copy.deepcopy(fresh), AlignmentState(), 100)
    assert batch.batch["robot_credit"].sum() == 0
    for q in fresh.non_tensor_batch["robot_requests"][0]:
        q["token_versions"] = [101, 101]
    cache = store(tmp_path)
    cache.process(fresh)
    replay = cache.process(group(tmp_path, "failed"))
    batch, _, metrics = prepare_batch(replay, AlignmentState(), 100)
    assert batch.batch["robot_credit"][3].sum() == 0
    assert metrics["replay/credit_bypassed_tokens"] == 0


def test_historical_import_reloads_existing_owner_and_materializes_once(
    tmp_path, monkeypatch
):
    from verl.experimental.fully_async_policy import success_rebuild

    owner = store(tmp_path)
    source = group(tmp_path, "historical", True, created=100)
    digest, case, created = owner._case(source, 0)
    row = copy.deepcopy(source[:1])
    row.meta_info = {}
    built = []

    class Builder:
        def __init__(self, *args):
            pass

        def build(self, descriptor):
            built.append(descriptor)
            return row

    monkeypatch.setattr(success_rebuild, "HistoricalCarrierBuilder", Builder)
    importer = store(tmp_path)
    record = dict(
        case=case,
        created_ns=created,
        episode=source.non_tensor_batch["robot_output"][0],
        file=digest + ".pkl",
        replays=0,
    )
    descriptor = dict(
        episode=record["episode"], model_path="sft", trace_sha256="original"
    )
    assert importer.import_descriptors([(digest, record, descriptor)]) == 1
    assert not owner.index
    for tag in ["failed", "failed-again"]:
        replayed = owner.process(group(tmp_path, tag, created=200))
        assert replayed.non_tensor_batch["robot_replay"][3]
        assert replayed.non_tensor_batch["robot_output"][3] == record["episode"]
    assert len(built) == 1
    owner.process(group(tmp_path, "new-native-success", True, created=300))
    assert importer.import_descriptors([(digest, record, descriptor)]) == 0


def test_historical_record_requires_exact_prefix_probabilities_and_image_hashes(
    tmp_path,
):
    import hashlib

    from PIL import Image

    from verl.experimental.fully_async_policy.success_rebuild import check_episode

    source = group(tmp_path, "historical", True)
    ep = tmp_path / "historical-0"
    (ep / "episode-result.json").write_text(json.dumps(dict(environment_success=True)))
    qs = copy.deepcopy(source.non_tensor_batch["robot_requests"][0])
    image = Image.new("RGB", (2, 2), color="red")
    path = str(ep / "original.png")
    image.save(path)
    digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
    for q in qs:
        q.update(image_paths=[path], image_hashes=[digest])
    trace = dict(
        schema="robot-pyrua/v1", reward=1, requests=qs, value_critic_enabled=False
    )
    target = ep / "training-requests.json"
    target.write_text(json.dumps(trace))
    layout = dict(prompt_length=2, response_length=5)
    assert check_episode(ep, layout, max_version=0)["report"]["values"] == [0, 0]
    qs[0]["token_ids"][0] = 99
    target.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="exact-prefix"):
        check_episode(ep, layout)
    qs[0]["token_ids"][0] = 12
    qs[0]["sampled_logprobs"] = []
    target.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="probabilities"):
        check_episode(ep, layout)
    qs[0]["sampled_logprobs"] = [-3, -3]
    target.write_text(json.dumps(trace))
    Image.new("RGB", (2, 2), color="blue").save(path)
    with pytest.raises(ValueError, match="hash mismatch"):
        check_episode(ep, layout)


def test_replay_use_limit_resets_only_when_a_new_success_is_cached(tmp_path):
    cache = store(tmp_path)
    cache.max_replays = 1
    cache.process(group(tmp_path, "success", True, created=100))
    first = cache.process(group(tmp_path, "first-fail", created=200))
    assert first.non_tensor_batch["robot_replay"].sum() == 1
    limited = cache.process(group(tmp_path, "second-fail", created=300))
    assert not limited.non_tensor_batch["robot_replay"].any()
    assert limited.non_tensor_batch["robot_replay_limited"].all()
    cache.process(group(tmp_path, "new-success", True, created=400))
    next_failure = cache.process(group(tmp_path, "third-fail", created=500))
    assert next_failure.non_tensor_batch["robot_replay"].sum() == 1
    assert next_failure.non_tensor_batch["robot_output"][3].endswith("new-success-0")
