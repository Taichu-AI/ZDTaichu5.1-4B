# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Taichu dynamic image preprocessing and native position IDs."""

import os
import unittest
from types import SimpleNamespace

import torch
from PIL import Image

from verl.experimental.agent_loop.agent_loop import AgentLoopWorker
from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.utils.model import extract_multi_modal_inputs
from verl.utils.tensordict_utils import list_of_dict_to_tensordict
from verl.utils.tokenizer import build_multimodal_processor_inputs, hf_processor
from verl.utils.tokenizer.chat_template import apply_chat_template
from verl.workers.rollout.utils import prepare_vllm_prompt_ids


class TaichuMultimodalTests(unittest.TestCase):
    def test_dynamic_images_are_aggregated_without_stacking(self):
        _check_dynamic_images_are_aggregated_without_stacking()

    @unittest.skipUnless(os.environ.get("ZDTAICHU_TEST_MODEL"), "set ZDTAICHU_TEST_MODEL to a local checkpoint")
    def test_real_taichu_processor_images_and_positions(self):
        _check_real_taichu_processor_images_and_positions()

    @unittest.skipUnless(os.environ.get("ZDTAICHU_TEST_MODEL"), "set ZDTAICHU_TEST_MODEL to a local checkpoint")
    def test_vllm_prompt_restores_original_image_placeholders(self):
        processor = hf_processor(os.environ["ZDTAICHU_TEST_MODEL"], trust_remote_code=True, local_files_only=True)
        images = [Image.new("RGB", (128, 128)), Image.new("RGB", (128, 192))]
        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Open the drawer."}]},
            {"role": "assistant", "content": "Let me check."},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "New observation."}]},
        ]
        text = apply_chat_template(processor, messages, tokenize=False)
        expanded = build_multimodal_processor_inputs(processor, text=[text], images=images)["input_ids"][0].tolist()
        expected = processor.tokenizer.encode(text, add_special_tokens=False)
        assert expanded.count(processor.image_token_id) > len(images)
        assert prepare_vllm_prompt_ids(expanded, processor, has_images=True) == expected


class TaichuToolObservationTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(os.environ.get("ZDTAICHU_TEST_MODEL"), "set ZDTAICHU_TEST_MODEL to a local checkpoint")
    async def test_multimodal_continuation_can_exceed_initial_prompt_budget(self):
        async def run_inline(executor, func):
            return func()

        processor = hf_processor(os.environ["ZDTAICHU_TEST_MODEL"], trust_remote_code=True, local_files_only=True)
        loop = ToolAgentLoop.__new__(ToolAgentLoop)
        loop.processor = processor
        loop.loop = SimpleNamespace(run_in_executor=run_inline)
        loop.apply_chat_template_kwargs = {}
        loop.system_prompt = []
        loop.rollout_config = SimpleNamespace(prompt_length=32, response_length=1024)
        images = [Image.new("RGB", (256, 256)), Image.new("RGB", (256, 384))]
        messages = [
            {"role": "tool", "content": "Camera observations."},
            {"role": "user", "content": [{"type": "image"}, {"type": "image"}]},
        ]

        with self.assertRaisesRegex(ValueError, "exceeding rollout.prompt_length=32"):
            await loop.apply_chat_template(messages, images=images, mm_processor_kwargs={})
        loop.rollout_config.prompt_length = loop.rollout_config.response_length
        expected = await loop.apply_chat_template(messages, images=images, mm_processor_kwargs={})

        loop.rollout_config.prompt_length = 32
        response = await loop.apply_chat_template(
            messages, images=images, mm_processor_kwargs={}, remove_system_prompt=True
        )
        self.assertEqual(response, expected)
        self.assertGreater(len(response), loop.rollout_config.prompt_length)


def _check_dynamic_images_are_aggregated_without_stacking():
    small = torch.zeros(3, 8, 8)
    wide = torch.ones(3, 8, 12)
    marker = torch.tensor([1])
    result = extract_multi_modal_inputs(
        [
            {"pixel_values": [small, wide], "_verl_dynamic_image_list": marker},
            {"pixel_values": torch.stack([small, small]), "_verl_dynamic_image_list": marker},
        ]
    )
    assert len(result["pixel_values"]) == 4
    assert torch.equal(result["pixel_values"][1], wide)
    assert "_verl_dynamic_image_list" not in result

    # TransferQueue wraps each trajectory's multimodal inputs in non-tensor data.
    td = list_of_dict_to_tensordict(
        [{"multi_modal_inputs": {"pixel_values": [small, wide], "_verl_dynamic_image_list": marker}}]
    )
    restored = extract_multi_modal_inputs(td["multi_modal_inputs"])
    assert len(restored["pixel_values"]) == 2
    assert torch.equal(restored["pixel_values"][1], wide)
    ordinary = extract_multi_modal_inputs([{"pixel_values": small.unsqueeze(0)}] * 2)
    assert ordinary["pixel_values"].shape == (2, 3, 8, 8)


def _check_real_taichu_processor_images_and_positions():
    processor = hf_processor(os.environ["ZDTAICHU_TEST_MODEL"], trust_remote_code=True, local_files_only=True)
    assert processor is not None
    images = [Image.new("RGB", (128, 128), (10, 20, 30)), Image.new("RGB", (128, 192), (100, 40, 60))]
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Open drawer"}, *({"type": "image"} for _ in images)]}
    ]
    text = apply_chat_template(processor, messages, tokenize=False)
    original = build_multimodal_processor_inputs(processor, text=[text], images=images, mm_processor_kwargs={})
    ids = original["input_ids"]

    worker = AgentLoopWorker.__new__(AgentLoopWorker)
    worker.processor = processor
    worker.tokenizer = processor.tokenizer
    output = SimpleNamespace(multi_modal_data={"images": images}, mm_processor_kwargs={})
    features = worker._compute_multi_modal_inputs(output, ids)
    assert all(torch.equal(a, b) for a, b in zip(features["pixel_values"], original["pixel_values"], strict=True))
    assert torch.equal(features["image_grid_thw"], original["image_grid_thw"])
    expected, _ = processor.get_rope_index(
        input_ids=ids, image_grid_thw=features["image_grid_thw"], attention_mask=torch.ones_like(ids)
    )
    positions = worker._compute_position_ids(ids, torch.ones_like(ids), features)
    assert positions.shape == (1, 4, ids.shape[-1])
    assert torch.equal(positions[:, 1:, :], expected.transpose(0, 1))
