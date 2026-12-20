"""Robot consumer lifecycle on the existing fully asynchronous trainer."""

import hashlib
import os
import random
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from verl.trainer.ppo.robot_policy import (
    CAPABILITIES,
    SCHEMA,
    AlignmentState,
    prepare_batch,
    request_cost_options,
    request_sampling_options,
)
from verl.utils.debug import marked_timer

from .robot_metrics import collect_metrics, scalar_metrics


def write_effective_config(config):
    """Fail early on unsupported sampling, and persist a reviewable run manifest."""
    from omegaconf import OmegaConf

    rollout = config.actor_rollout_ref.rollout
    actor = config.actor_rollout_ref.actor
    if (
        rollout.temperature != 1.0
        or rollout.top_p != 1.0
        or rollout.top_k not in (-1, 0)
        or rollout.logprobs_mode != "raw_logprobs"
    ):
        raise ValueError(
            "Robot requires unfiltered temperature-1 sampling and raw logprobs"
        )
    if actor.ppo_epochs != 1 or actor.policy_loss.loss_mode != "vanilla":
        raise ValueError("Robot training requires one official PPO update per batch")
    if actor.loss_agg_mode != "seq-mean-token-mean":
        raise ValueError(
            "Request sampling weights require seq-mean-token-mean aggregation"
        )
    if actor.use_kl_loss or config.algorithm.use_kl_in_reward:
        raise ValueError(
            "Robot training uses native rewards without reference-policy KL"
        )
    if (
        config.async_training.require_batches != 1
        or config.async_training.trigger_parameter_sync_step != 1
    ):
        raise ValueError(
            "Robot training consumes one full batch per optimizer update and weight sync"
        )
    if config.algorithm.gamma != 1:
        raise ValueError("Robot training requires undiscounted GAE")
    sampling = request_sampling_options(config.algorithm)
    request_cost_options(config.algorithm)
    selection = dict(
        mode="uniform",
        replacement=False,
        pool="nonzero_advantage_with_token_credit",
        filtering="before_sampling",
        positive_credit_filter="explicit_protocol_or_code_error",
        outcome_adv_filter=sampling["outcome_adv_filter"],
        random_per_trajectory=sampling["max_requests"],
        inclusion_correction="inverse_first_order_probability",
    )
    manifest = dict(
        algorithm_version=SCHEMA,
        policy_loss="verl/vanilla",
        request_selection=selection,
        reward_capabilities=CAPABILITIES,
        effective_config=OmegaConf.to_container(config, resolve=True),
    )

    # Runtime environment values may be explicitly supplied by callers.
    def redact(value):
        if isinstance(value, dict):
            return {
                k: "<redacted>"
                if any(s in k.lower() for s in ("api_key", "password", "secret"))
                else redact(v)
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [redact(v) for v in value]
        return value

    target = (
        Path(config.trainer.default_local_dir).parent / "robot-effective-config.yaml"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(redact(manifest)), target)


def fingerprint(trainer):
    # The parquet contents include the bank's start identities and exclusion result.
    path = trainer.config.data.train_files
    if isinstance(path, (list, tuple)) or not isinstance(path, str):
        paths = list(path)
    else:
        paths = [path]
    result = dict(
        objective="robot_ppo_uniform/v1",
        model=trainer.config.actor_rollout_ref.model.path,
        starts=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths],
    )
    result["reward_policy"] = request_cost_options(
        getattr(trainer.config, "algorithm", {})
    )
    algorithm = getattr(trainer.config, "algorithm", {})
    if not algorithm.get("robot_value_critic_enable", True):
        result["value_critic"] = "disabled"
    return result


def save_state(trainer, directory):
    target = Path(directory) / "robot_state.pt"
    tmp = target.with_suffix(".tmp")
    torch.save(
        dict(
            alignment=trainer.robot_state.state_dict(),
            fingerprint=fingerprint(trainer),
            python_rng=random.getstate(),
            numpy_rng=np.random.get_state(),
            torch_rng=torch.get_rng_state(),
        ),
        tmp,
    )
    os.replace(tmp, target)


def load_state(trainer, directory):
    target = Path(directory) / "robot_state.pt"
    if not target.is_file():
        raise ValueError(
            "This checkpoint has no Robot training state; start a new run for this objective"
        )
    saved = torch.load(target, weights_only=False)
    # The stored fingerprint is provenance, not a restriction on checkpoint reuse.
    trainer.robot_state = AlignmentState.restore(saved["alignment"])
    random.setstate(saved["python_rng"])
    np.random.set_state(saved["numpy_rng"])
    torch.set_rng_state(saved["torch_rng"])


async def read_actor_window(client, count, loads):
    """Overlap CPU decoding with one FIFO receive, never reading beyond this update."""
    import asyncio

    rows = []
    depth = 0
    item = await client.get_sample()
    while item is not None:
        payload, depth = item
        if payload is None:
            break
        if len(rows) + 1 == count:
            rows.append(loads(payload))
            break
        row, item = await asyncio.gather(
            asyncio.to_thread(loads, payload), client.get_sample()
        )
        rows.append(row)
    return rows, depth


def _prefix_images(inputs, length, original_length):
    """Slice Taichu image features only at a verified complete image boundary."""
    if not inputs:
        return inputs
    if "_verl_dynamic_image_list" not in inputs:
        return None
    types = inputs.get("mm_token_type_ids")
    counts = inputs.get("num_image_tokens")
    if (
        types is None
        or types.shape != (1, original_length)
        or counts is None
        or counts.ndim != 1
    ):
        return None
    if int(counts.sum()) != int((types == 1).sum()):
        return None
    prefix = types[:, :length]
    tokens = int((prefix == 1).sum())
    ends = counts.cumsum(0)
    keep = int((ends <= tokens).sum())
    if not keep or int(ends[keep - 1]) != tokens:
        return None
    sliced = {
        "mm_token_type_ids": prefix.contiguous(),
        "_verl_dynamic_image_list": inputs["_verl_dynamic_image_list"],
    }
    for key, value in inputs.items():
        if key in sliced:
            continue
        if key not in {
            "pixel_values",
            "image_grid_thw",
            "num_image_tokens",
            "num_patches",
            "images_seqlens",
            "image_flags",
        }:
            return None
        if not isinstance(value, (torch.Tensor, list, tuple)) or (
            torch.is_tensor(value) and not value.ndim
        ):
            return None
        if len(value) != len(counts):
            return None
        sliced[key] = value[:keep]
    return sliced


def actor_view(batch, options, metrics):
    # Keep the full rollout for dashboard statistics, replay and auditing.
    view = batch.select(
        batch_keys=[
            key
            for key in batch.batch.keys()
            if key
            not in {
                "token_level_scores",
                "token_level_rewards",
                "returns",
                "rollout_log_probs",
                "rm_scores",
            }
        ],
        non_tensor_batch_keys=["multi_modal_inputs"],
        meta_info_keys=list(batch.meta_info),
    )
    # The standard PPO loss consumes the usual mask and correction-weight fields.
    # Diagnostics keep the original sampled spans on the full rollout batch.
    mask = view.batch["response_mask"] * view.batch["robot_credit"].to(
        view.batch["response_mask"].dtype
    )
    valid = batch.meta_info["robot_valid_trajectories"]
    lengths = mask.sum(-1, keepdim=True)
    view.batch["response_mask"] = mask
    view.batch["rollout_is_weights"] = (
        view.batch["robot_weights"] * lengths * (len(batch) / valid)
    )
    for field in ("robot_credit", "robot_weights"):
        view.batch.pop(field)
    if not options.get("robot_trim_suffix", False):
        return view
    # Causal predictions only require observations up to the last selected answer.
    # Retain its final label for the shifted log-probability and entropy calculation.
    attention = view.batch["attention_mask"].clone()
    mask = view.batch["response_mask"]
    prompt_width = attention.shape[1] - mask.shape[1]
    images = view.non_tensor_batch.get("multi_modal_inputs")
    if images is not None:
        images = images.copy()
        view.non_tensor_batch["multi_modal_inputs"] = images
    lengths = attention.sum(-1).tolist()
    prompts = attention[:, :prompt_width].sum(-1).tolist()
    skipped = 0
    for i, total in enumerate(lengths):
        positions = mask[i].nonzero(as_tuple=True)[0]
        if not len(positions):
            continue
        stop = int(positions[-1]) + 1
        length = prompts[i] + stop
        if length >= total:
            continue
        if images is not None and images[i]:
            prefix = _prefix_images(images[i], length, total)
            if prefix is None:
                skipped += 1
                continue
            images[i] = prefix
        attention[i, prompt_width + stop :] = 0
    view.batch["attention_mask"] = attention
    retained = attention.sum(-1).tolist()
    view.meta_info["global_token_num"] = retained
    metrics["robot/actor_input_tokens"] = sum(retained)
    metrics["robot/trimmed_tokens"] = sum(lengths) - sum(retained)
    metrics["robot/trim_fallbacks"] = skipped
    metrics["robot/selected_head_fraction"] = int(mask.sum()) / max(1, sum(retained))
    return view


async def fit(trainer):
    state = trainer.robot_state
    config = trainer.config
    options = config.get("async_training", {})
    limit = config.trainer.total_training_steps
    if config.actor_rollout_ref.actor.policy_loss.loss_mode != "vanilla":
        raise ValueError("robot_llm_gae requires the official vanilla PPO loss")
    if trainer.trigger_parameter_sync_step != 1 or trainer.require_batches != 1:
        raise ValueError("Robot consumes one complete batch per update/sync")
    if config.actor_rollout_ref.actor.get("ppo_epochs", 1) != 1:
        raise ValueError("Robot requires exactly one PPO epoch per consumed batch")
    print(
        f"[Robot] {SCHEMA}; policy_loss=vanilla; "
        f"use_fused_kernels={config.actor_rollout_ref.model.use_fused_kernels}; "
        f"reward capabilities: {CAPABILITIES}"
    )
    if state.collection_round:
        trainer.progress_bar.update(state.collection_round)
    last_saved = state.collection_round
    while state.collection_round < limit:
        trainer.global_steps = state.collection_round + 1
        trainer.metrics = {"training/global_step": trainer.global_steps}
        trainer.timing_raw = {}
        started = monotonic()
        trainer.reward_tensor = None
        trainer.reward_extra_infos_dict = {}
        batch = await trainer._fit_generate(None)
        # Do not discard group boundaries while balancing: prepare_batch joins by uid.
        adv_started = monotonic()
        # The first update uses scale 1; following updates use the saved EMA.
        first_full = state.sigma is None
        batch, signal, metrics = prepare_batch(
            batch,
            state,
            trainer.current_param_version,
            tokenizer=getattr(trainer, "tokenizer", None),
            **request_sampling_options(config.algorithm),
            **request_cost_options(config.algorithm),
            advantage_scale=1.0 if first_full else None,
            max_staleness=config.algorithm.get("robot_max_staleness", 2),
            lam=config.algorithm.lam,
            max_context_tokens=(
                config.actor_rollout_ref.rollout.max_model_len
                or (
                    config.actor_rollout_ref.rollout.prompt_length
                    + config.actor_rollout_ref.rollout.response_length
                )
            ),
        )
        if first_full:
            state.sigma = metrics["robot/adv_std"] or 1.0
        metrics["robot/sigma_next"] = state.sigma
        trainer.timing_raw["adv"] = monotonic() - adv_started
        trainer.metrics.update(metrics)
        batch.meta_info["temperature"] = 1.0
        batch = trainer._fit_compute_reward(batch)
        batch.batch["token_level_scores"] = trainer.reward_tensor
        batch.batch["token_level_rewards"] = trainer.reward_tensor.clone()
        if signal:
            view_started = monotonic()
            training_view = actor_view(batch, options, trainer.metrics)
            if options.get("robot_trim_suffix", False) and config.trainer.balance_batch:
                trainer._balance_batch(training_view, metrics=trainer.metrics)
                training_view.meta_info["global_token_num"] = (
                    training_view.batch["attention_mask"].sum(-1).tolist()
                )
            trainer.timing_raw["actor_prepare"] = monotonic() - view_started
            trainer._fit_update_actor(training_view)
            del training_view
            state.optimizer_updates += 1
            trainer.current_param_version = state.optimizer_updates
            with marked_timer("param_sync", trainer.timing_raw):
                await trainer.checkpoint_manager.update_weights(
                    global_steps=trainer.current_param_version
                )
            trainer._fit_dump_data(batch)
        # Queue admission accounting must progress even when no weights change.
        await trainer.rollouter.reset_staleness.remote()
        state.collection_round += 1
        trainer.timing_raw["step"] = monotonic() - started
        trainer.metrics.update(
            {
                "robot/optimizer_updates": state.optimizer_updates,
                "robot/valid_total": state.valid_trajectories,
                "robot/lr": config.actor_rollout_ref.actor.optim.lr
                * batch.meta_info["robot_lr_scale"],
                "training/optimizer_skipped": int(not signal),
            }
        )
        trainer.metrics.update(
            collect_metrics(
                batch,
                trainer.timing_raw,
                config.trainer.nnodes * config.trainer.n_gpus_per_node,
                **request_cost_options(config.algorithm),
            )
        )
        trainer.logger.log(
            data=scalar_metrics(trainer.metrics), step=state.collection_round
        )
        del batch
        trainer.progress_bar.update(1)
        test_freq = getattr(config.trainer, "test_freq", -1)
        validation_due = test_freq > 0 and state.collection_round % test_freq == 0
        if (
            (
                config.trainer.save_freq > 0
                and state.collection_round % config.trainer.save_freq == 0
            )
            or validation_due
            or state.collection_round == limit
        ):
            trainer._save_checkpoint()
            last_saved = state.collection_round
        await trainer._fit_validate()
    if last_saved != state.collection_round:
        trainer._save_checkpoint()
    trainer.progress_bar.close()
