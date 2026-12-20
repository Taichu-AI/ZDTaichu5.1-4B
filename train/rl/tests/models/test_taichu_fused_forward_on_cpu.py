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

"""Regression coverage for Taichu's packed Megatron fused forward."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch


class TaichuFusedForwardTests(unittest.TestCase):
    def test_registry_packs_mixed_image_batch_and_forwards_temperature(self):
        try:
            from megatron.core import parallel_state
        except ModuleNotFoundError as exc:
            if exc.name == "megatron":
                self.skipTest("Megatron Core is not installed")
            raise

        from verl.models.mcore.registry import get_mcore_forward_fused_model_engine_fn

        image_token = 248056
        rows = [torch.tensor([10, image_token, image_token, 11, 12]), torch.tensor([13, image_token, 14, 15])]
        ids = torch.nested.as_nested_tensor(rows, layout=torch.jagged)
        pixels = [torch.zeros(3, 32, 64), torch.ones(3, 32, 32)]
        grids = torch.tensor([[1, 2, 4], [1, 2, 2]])
        mm_types = torch.tensor([[0, 1, 1, 0, 0], [0, 1, 0, 0, 0]])
        flat_values = torch.arange(12, dtype=torch.float32)
        model = Mock(
            pre_process=True,
            post_process=True,
            config=SimpleNamespace(fp8=None),
            return_value=SimpleNamespace(log_probs=flat_values, entropy=flat_values + 1),
        )
        config = SimpleNamespace(architectures=["ZDTaichu5_1_ForConditionalGeneration"])
        forward = get_mcore_forward_fused_model_engine_fn(config)

        with (
            patch.object(parallel_state, "get_tensor_model_parallel_world_size", return_value=4),
            patch.object(parallel_state, "get_context_parallel_world_size", return_value=1),
            patch.object(parallel_state, "get_context_parallel_rank", return_value=0),
            patch.object(parallel_state, "get_context_parallel_group", return_value=None),
        ):
            output = forward(
                model,
                ids,
                ids.clone(),
                {"pixel_values": pixels, "image_grid_thw": grids, "mm_token_type_ids": mm_types},
                temperature=0.8,
                calculate_entropy=True,
                pad_token_id=0,
            )

        kwargs = model.call_args.kwargs
        assert kwargs["input_ids"].tolist() == [
            [10, image_token, image_token, 11, 12, 0, 0, 0, 13, image_token, 14, 15]
        ]
        assert kwargs["attention_mask"].tolist() == [[1, 1, 1, 1, 1, 0, 0, 0, 2, 2, 2, 2]]
        assert kwargs["mm_token_type_ids"].tolist() == [[0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0]]
        assert kwargs["extra_block_kwargs"] == {"temperature": 0.8}
        assert "temperature" not in kwargs
        assert torch.equal(kwargs["image_grid_thw"], grids)
        for actual, expected in zip(kwargs["pixel_values"], pixels, strict=True):
            assert torch.equal(actual, expected)
        assert torch.equal(kwargs["labels"][0, :4], rows[0][1:])
        assert torch.equal(kwargs["labels"][0, 8:11], rows[1][1:])
        assert torch.equal(output["log_probs"][0], flat_values[:5])
        assert torch.equal(output["log_probs"][1], flat_values[8:])
        assert torch.equal(output["entropy"][1], flat_values[8:] + 1)
