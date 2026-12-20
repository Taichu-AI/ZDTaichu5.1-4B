# Copyright (c) ModelScope Contributors. All rights reserved.
import json
import os
import pytest
import torch
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch


@pytest.fixture(scope='module')
def hf_config():
    from transformers import AutoConfig
    path = os.environ.get('ZDTAICHU51_TEST_MODEL')
    if not path:
        pytest.skip('Set ZDTAICHU51_TEST_MODEL to a local ZDTaichu5.1 HF checkpoint.')
    return AutoConfig.from_pretrained(path, trust_remote_code=True)


def test_decoder_config_and_registry(hf_config):
    from mcore_bridge.config import ModelConfig
    from mcore_bridge.config.model_config import linear_attn_freq_type
    from mcore_bridge.model import get_model_meta

    from swift.megatron.model.zdtaichu5_1 import ZDTaichu51Bridge, zdtaichu51_mcore_config
    config = zdtaichu51_mcore_config(hf_config)
    assert config['hf_model_type'] == 'zdtaichu5_1'
    assert hf_config.model_type == 'zdtaichu5_1'
    assert config['hf_config'] is hf_config
    assert config['experimental_attention_variant'] == 'gated_delta_net'
    assert config['position_embedding_type'] == 'mrope'
    assert config['qk_layernorm'] and config['layernorm_zero_centered_gamma']
    assert config['attention_output_gate']
    expected = [int(layer == 'linear_attention') for layer in hf_config.llm_config.layer_types]
    assert linear_attn_freq_type(config['linear_attention_freq']) == expected
    assert expected.count(1) == 24
    # Exercise the real config constructor without allocating distributed bridge groups.
    with patch.object(ZDTaichu51Bridge, '__init__', return_value=None):
        parsed = ModelConfig(**{**config, 'mtp_num_layers': 0})
    assert parsed.linear_attention_freq == expected
    assert get_model_meta('zdtaichu5_1').bridge_cls is ZDTaichu51Bridge
    assert ZDTaichu51Bridge.hf_lm_head_key == 'language_model.lm_head.weight'


def test_visual_tensor_keys_and_shapes(hf_config):
    from safetensors import safe_open

    from swift.megatron.model.zdtaichu5_1 import ZDTaichu51Vit
    with torch.device('meta'):
        visual = ZDTaichu51Vit.__new__(ZDTaichu51Vit)
        torch.nn.Module.__init__(visual)
        visual.config = SimpleNamespace(params_dtype=torch.bfloat16, vit_gradient_checkpointing=True)
        visual.prepare_model(hf_config)
    root = Path(hf_config.name_or_path)
    index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    expected = {key for key in index if key.startswith(('vision_model.', 'mlp1.'))}
    actual = visual.state_dict()
    assert set(actual) == expected
    for filename in {index[key] for key in expected}:
        with safe_open(root / filename, framework='pt', device='cpu') as tensors:
            for key in expected:
                if index[key] == filename:
                    assert list(actual[key].shape) == tensors.get_slice(key).get_shape(), key
    assert any('video_embedder' in key for key in actual)
    assert visual.vision_model.model.grad_checkpointing


def test_rope_matches_checkpoint_for_image_and_video(hf_config):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    from swift.template.templates.zdtaichu5_1 import get_rope_index
    cls = get_class_from_dynamic_module(hf_config.auto_map['AutoModelForCausalLM'], hf_config.name_or_path)
    stub = SimpleNamespace(img_context_token_id=248056, video_context_token_id=248057)
    stub.get_vision_position_ids = MethodType(cls.get_vision_position_ids, stub)
    ids = torch.tensor([[7, 248056, 248056, 248056, 248056, 8, 248057, 9, 248057, 10]])
    images = torch.tensor([[1, 4, 4]])
    videos = torch.tensor([[2, 2, 2]])
    expected, _ = cls.get_rope_index(stub, ids, image_grid_thw=images, video_grid_thw=videos)
    torch.testing.assert_close(get_rope_index(ids, images, videos), expected)


@pytest.mark.parametrize('global_sample_mean', [False, True])
def test_trainer_sample_loss_contract(global_sample_mean):
    pytest.importorskip('mcore_bridge')
    from swift.megatron.trainers.trainer import MegatronTrainer
    trainer = SimpleNamespace(
        args=SimpleNamespace(
            enable_dft_loss=False,
            enable_channel_loss=False,
            sft_loss_normalization='sample',
            context_parallel_size=1,
            calculate_per_token_loss=global_sample_mean))
    losses = torch.tensor([[1., 3., 10., 10., 10., 99.]], requires_grad=True)
    labels = torch.tensor([[1, 1, 1, 1, 1, -100]])
    packed = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 2, 6], dtype=torch.int32))
    result = MegatronTrainer.loss_func(trainer, losses, labels=labels, packed_seq_params=packed)
    if global_sample_mean:
        loss, count, metrics = result
        assert loss.item() == 12 and count.item() == 2
        loss = loss / count
        torch.testing.assert_close(metrics['loss'], torch.tensor([12., 2.]))
    else:
        loss, metrics = result
        assert loss.item() == 6
        torch.testing.assert_close(metrics['loss'], torch.tensor([6., 1.]))
    loss.backward()
    torch.testing.assert_close(losses.grad, torch.tensor([[.25, .25, 1 / 6, 1 / 6, 1 / 6, 0.]]))


def test_default_token_loss_is_unchanged():
    pytest.importorskip('mcore_bridge')
    from swift.megatron.trainers.trainer import MegatronTrainer
    trainer = SimpleNamespace(
        args=SimpleNamespace(enable_dft_loss=False, enable_channel_loss=False, sft_loss_normalization='token'))
    losses = torch.tensor([[1., 3., 10., 10., 10., 99.]], requires_grad=True)
    labels = torch.tensor([[1, 1, 1, 1, 1, -100]])
    loss, count, metrics = MegatronTrainer.loss_func(trainer, losses, labels=labels)
    assert loss.item() == 34 and count.item() == 5
    torch.testing.assert_close(metrics['loss'], torch.tensor([34., 5.]))
