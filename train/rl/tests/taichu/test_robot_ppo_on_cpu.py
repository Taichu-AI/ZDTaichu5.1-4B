"""Request sampling weights and credit masks entering the official PPO loss."""

import copy

import numpy as np
import torch
from tensordict import TensorDict

from verl import DataProto
from verl.experimental.fully_async_policy.robot_training import actor_view
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla
from verl.workers.config import ActorConfig


def test_official_ppo_preserves_request_weighting_across_microbatches():
    old = torch.full((4, 4), -3.0)
    advantages = torch.tensor(
        [
            [1.0, -2.0, 3.0, 0.0],
            [-1.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [4.0, 4.0, 4.0, 4.0],
        ]
    )
    credit = torch.tensor(
        [
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )
    weights = torch.tensor(
        [
            [0.25, 0.25, 0.25, 0.0],
            [0.5, 0.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.125, 0.125, 0.125, 0.125],
        ]
    )
    batch = DataProto(
        batch=TensorDict(
            dict(
                response_mask=torch.ones(4, 4, dtype=torch.long),
                old_log_probs=old,
                advantages=advantages,
                robot_credit=credit,
                robot_weights=weights,
            ),
            batch_size=[4],
        ),
        non_tensor_batch=dict(multi_modal_inputs=np.array([{}] * 4, dtype=object)),
        meta_info=dict(robot_valid_trajectories=3),
    )
    view = actor_view(batch, {}, {})
    assert batch.batch["response_mask"].eq(1).all()
    assert "robot_credit" in batch.batch and "robot_credit" not in view.batch
    assert view.batch["response_mask"].bool().equal(credit.bool())
    logp = old.clone().requires_grad_(True)
    config = ActorConfig(strategy="megatron", rollout_n=4, use_dynamic_bsz=True)
    config.global_batch_info.update(global_batch_size=4)

    def evaluate(indices):
        return compute_policy_loss_vanilla(
            old[indices],
            logp[indices],
            advantages[indices],
            view.batch["response_mask"][indices],
            loss_agg_mode="seq-mean-token-mean",
            config=config,
            rollout_is_weights=view.batch["rollout_is_weights"][indices],
        )[0]

    full = evaluate(slice(None))
    expected = -(advantages * credit * weights).sum() / 3
    torch.testing.assert_close(full, expected)
    torch.testing.assert_close(evaluate(slice(0, 1)) + evaluate(slice(1, 4)), full)
    full.backward()
    torch.testing.assert_close(logp.grad, -advantages * credit * weights / 3)


def test_shared_request_defaults_match_libero():
    from verl.trainer.ppo.robot_policy import request_sampling_options

    assert request_sampling_options({}) == dict(outcome_adv_filter=True, max_requests=8)
    assert request_sampling_options({"robot_outcome_adv_filter": False}) == dict(
        outcome_adv_filter=False, max_requests=8
    )


def test_filtered_sampling_preserves_full_trajectory_ppo_loss_and_gradient(monkeypatch):
    from verl.trainer.ppo.robot_policy import AlignmentState, prepare_batch

    response = list(range(12, 19))
    requests = []
    for index, (start, end, versions) in enumerate(
        [(0, 1, [0]), (1, 3, [0, 0]), (3, 6, [0, None, 0]), (6, 7, [None])], 1
    ):
        requests.append(
            dict(
                request_index=index,
                start=start,
                end=end,
                prompt_token_ids=[10] + response[:start],
                token_ids=response[start:end],
                sampled_logprobs=[-3.0] * (end - start),
                token_versions=versions,
                standard_xml=True,
                calls=[dict(name="python", result=dict(ok=True, primitive_calls=[]))],
            )
        )
    rows = np.empty(1, dtype=object)
    rows[0] = requests
    original = DataProto(
        batch=TensorDict(
            dict(
                input_ids=torch.tensor([[10] + response]),
                attention_mask=torch.ones(1, 8, dtype=torch.long),
                response_mask=torch.ones(1, 7, dtype=torch.long),
                rollout_log_probs=torch.full((1, 7), -3.0),
            ),
            batch_size=[1],
        ),
        non_tensor_batch=dict(
            robot_requests=rows,
            robot_values=np.zeros((1, 4), dtype=object),
            robot_return=np.array([1.0]),
            robot_episode=np.array([dict(environment_success=True)], dtype=object),
            robot_output=np.array(["full"], dtype=object),
            robot_value_fallback=np.zeros(1),
            uid=np.array(["group"], dtype=object),
            multi_modal_inputs=np.array([{}], dtype=object),
        ),
    )
    monkeypatch.setattr(
        AlignmentState, "advantages", lambda *args, **kwargs: ([[0, 2, -3, 4]], {})
    )
    config = ActorConfig(strategy="megatron", rollout_n=1, use_dynamic_bsz=True)
    config.global_batch_info.update(global_batch_size=1)

    def evaluate(identity, cap):
        data = copy.deepcopy(original)
        data.non_tensor_batch["robot_output"][0] = identity
        data, signal, metrics = prepare_batch(
            data, AlignmentState(), 0, max_requests=cap
        )
        assert signal and metrics["robot/trainable_requests"] == 2
        view = actor_view(data, {}, {})
        old = view.batch["old_log_probs"]
        logp = old.clone().requires_grad_(True)
        loss, _ = compute_policy_loss_vanilla(
            old,
            logp,
            view.batch["advantages"],
            view.batch["response_mask"],
            loss_agg_mode="seq-mean-token-mean",
            config=config,
            rollout_is_weights=view.batch["rollout_is_weights"],
        )
        loss.backward()
        return loss.detach(), logp.grad, data.batch["response_mask"]

    full_loss, full_grad, _ = evaluate("full", -1)
    # Two credited tokens at +2 and two at -3; normalize by all seven original
    # tokens, including the zero-advantage and fully masked requests.
    torch.testing.assert_close(full_loss, torch.tensor(2 / 7))
    torch.testing.assert_close(full_grad, torch.tensor([[0, -2, -2, 3, 0, 3, 0]]) / 7)
    choices = {}
    for identity in range(64):
        loss, grad, mask = evaluate(f"draw-{identity}", 1)
        choices.setdefault(tuple(mask[0].nonzero().flatten().tolist()), (loss, grad))
        if len(choices) == 2:
            break
    assert len(choices) == 2
    torch.testing.assert_close(
        torch.stack([v[0] for v in choices.values()]).mean(), full_loss
    )
    torch.testing.assert_close(
        torch.stack([v[1] for v in choices.values()]).mean(0), full_grad
    )
