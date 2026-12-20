"""Generated media IDs retain text embeddings while observations retain vision."""

import asyncio
from types import SimpleNamespace as NS

import pytest
import torch

from verl.models.mcore.taichu_text_modalities import install_text_modality_forward
from verl.models.taichu_modalities import (
    input_modality_types,
    pad_input_modality_types,
    rope_input_ids,
)


class Tokenizer:
    vocab = {"<|image_pad|>": 10, "<|video_pad|>": 11, "<|audio_pad|>": 12}

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token)

    def convert_ids_to_tokens(self, token_id):
        return {v: k for k, v in self.vocab.items()}.get(token_id)


def test_assistant_modalities_are_text_including_prior_turns():
    ids = torch.tensor([[5, 10, 7, 10, 11, 12, 8, 10, 9]])
    assistant = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 0, 1]])
    original = ids.clone()
    types = input_modality_types(ids, assistant, Tokenizer())
    assert types.tolist() == [[0, 1, 0, 0, 0, 0, 0, 1, 0]]
    position_input = rope_input_ids(ids, types, Tokenizer())
    assert position_input.tolist() == [[5, 10, 7, 0, 0, 0, 8, 10, 9]]
    assert torch.equal(ids, original)
    # Role, rather than a repeated token ID/run, decides whether it is media.
    adjacent = torch.tensor([[10, 10]])
    assert input_modality_types(
        adjacent, torch.tensor([[0, 1]]), Tokenizer()
    ).tolist() == [[1, 0]]


def test_modality_map_survives_left_prompt_and_right_response_padding():
    ids = torch.tensor([[0, 0, 5, 10, 11, 12, 0], [0, 5, 10, 11, 0, 0, 0]])
    attention = torch.tensor([[0, 0, 1, 1, 1, 1, 0], [0, 1, 1, 1, 0, 0, 0]])
    assistant = torch.tensor([[0, 0, 0, 0, 1, 1, 0], [0, 0, 0, 1, 0, 0, 0]])
    padded_types = input_modality_types(ids, assistant, Tokenizer())
    # This is the per-row format stored by AgentLoopWorker and padded/collected
    # by extract_multi_modal_inputs before the engine removes input padding.
    rows = [row[keep.bool()] for row, keep in zip(padded_types, attention, strict=True)]
    collected = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
    assert collected.tolist() == [[0, 1, 0, 0], [0, 1, 0, 0]]
    assert torch.equal(pad_input_modality_types(collected, attention), padded_types)


def test_generation_keeps_sampling_tokens_and_probabilities(tmp_path):
    from examples.taichu.libero.robot_agent import RecordingClient

    params = {"temperature": 1.0, "logprobs": True}
    tokens, probabilities = [10, 11, 12], [-1.0, -2.0, -3.0]

    class Client:
        async def generate(self, **kwargs):
            assert kwargs["sampling_params"] is params
            assert "bad_words" not in kwargs["sampling_params"]
            return NS(
                token_ids=tokens,
                log_probs=probabilities,
                extra_fields={},
                stop_reason="completed",
            )

    owner = NS(
        current_request={},
        current_agent_id="test",
        image_cache={},
        _sessions={"test": NS(output=tmp_path)},
    )
    output = asyncio.run(
        RecordingClient(Client(), owner).generate(
            prompt_ids=[5], sampling_params=params
        )
    )
    assert output.token_ids == owner.current_request["token_ids"] == tokens
    assert owner.current_request["sampled_logprobs"] == probabilities


def test_vllm_does_not_deduplicate_assistant_image_tokens():
    from verl.workers.rollout.utils import prepare_vllm_prompt_ids

    processor = type("ZDTaichu5_1_Processor", (), {"image_token_id": 10})()
    ids = [5, 10, 10, 7, 10, 10, 11, 12]
    assert prepare_vllm_prompt_ids(
        ids, processor, has_images=True, assistant_spans=[[4, 8]]
    ) == [
        5,
        10,
        7,
        10,
        10,
        11,
        12,
    ]
    assert ids == [5, 10, 10, 7, 10, 10, 11, 12]


@pytest.mark.parametrize("fused", [False, True])
def test_bridge_preserves_generated_embeddings_and_gradients(monkeypatch, fused):
    import verl.models.mcore.zdtaichu5_1.vision  # noqa: F401

    class Language(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.word = torch.nn.Embedding(32, 4)
            self.rotary_pos_emb = NS()

        def embedding(self, input_ids, position_ids):
            return self.word(input_ids).transpose(0, 1)

        def forward(self, **kwargs):
            self.last = kwargs
            if "temperature" in kwargs:
                return NS(log_probs=kwargs["decoder_input"].sum(-1).transpose(0, 1))
            return kwargs["decoder_input"]

    class Base(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pre_process = True
            self.post_process = True
            self.patch_size = 16
            self.img_context_token_id, self.video_context_token_id = 10, 11
            self.config = NS(sequence_parallel=False, fp8=None)
            self.language_model = Language()
            self.feature = torch.nn.Parameter(torch.ones(1, 4))

        def extract_feature(self, images):
            return self.feature

    model = type("ZDTaichu5_1_Model", (Base,), {})()
    ids = torch.tensor([[5, 10, 7, 10, 11, 12, 8]])
    types = input_modality_types(
        ids, torch.tensor([[0, 0, 0, 1, 1, 1, 1]]), Tokenizer()
    )
    if fused:
        from megatron.core import parallel_state

        from verl.models.mcore.model_forward_fused import fused_forward_model_engine

        for name, value in (
            ("get_tensor_model_parallel_world_size", 2),
            ("get_context_parallel_world_size", 1),
            ("get_context_parallel_rank", 0),
            ("get_context_parallel_group", None),
        ):
            monkeypatch.setattr(parallel_state, name, lambda value=value: value)
        nested_ids = torch.nested.as_nested_tensor([ids[0]], layout=torch.jagged)
        # Do not install the adapter here: the actual fused entry must install it.
        result = fused_forward_model_engine(vision_model=True, packed_vlm=True)(
            model,
            nested_ids,
            nested_ids.clone(),
            {"mm_token_type_ids": types, "pixel_values": [torch.zeros(3, 32, 32)]},
            temperature=1.0,
            calculate_entropy=False,
            pad_token_id=0,
        )
        loss = result["log_probs"].values().sum()
        out = model.language_model.last["decoder_input"][: ids.shape[1]]
    else:
        install_text_modality_forward(model, {"mm_token_type_ids": types})
        out = model(
            input_ids=ids,
            mm_token_type_ids=types,
            pixel_values=[torch.zeros(3, 32, 32)],
        )
        loss = out.sum()
    assert torch.equal(model.language_model.last["input_ids"][:, : ids.shape[1]], ids)
    assert torch.equal(out[1, 0], model.feature[0])
    assert torch.equal(out[3:, 0], model.language_model.word(ids)[0, 3:])
    assert model.language_model.last["position_ids"].shape[:2] == (3, 1)
    loss.backward()
    assert model.feature.grad.abs().sum() > 0
    assert model.language_model.word.weight.grad[10:13].abs().sum(dim=1).min() > 0
    # Actual visual inputs remain strictly checked.
    with pytest.raises(ValueError, match="no pixel inputs"):
        model(input_ids=ids, mm_token_type_ids=types)
