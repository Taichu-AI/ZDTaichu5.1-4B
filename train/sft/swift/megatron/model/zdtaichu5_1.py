# Copyright (c) ModelScope Contributors. All rights reserved.
import importlib
import json
import os
import torch
from copy import deepcopy
from mcore_bridge import hf_to_mcore_config
from mcore_bridge.model.gpts.qwen3_next_gdn import Qwen3NextGDNBridgeMixin, Qwen3NextLoader
from mcore_bridge.model.mm_gpts.utils import HuggingFaceVit
from mcore_bridge.model.register import ModelMeta, register_model
from torch import nn
from transformers.dynamic_module_utils import get_class_from_dynamic_module


def zdtaichu51_mcore_config(hf_config):
    """Apply Qwen3.5 decoder rules without changing the exported custom HF config."""
    if os.environ.get('USE_MCORE_GDN', '1').lower() in {'0', 'false'}:
        raise ValueError('ZDTaichu5.1 requires USE_MCORE_GDN=1 for the Megatron training path.')
    if getattr(hf_config, 'image_resolution_mode', None) != 'nemotron_dynamic':
        raise ValueError('Expected a dynamic whole-image ZDTaichu5.1 checkpoint.')
    if getattr(hf_config, 'video_pruning_rate', 0.) not in (None, 0, 0.):
        raise ValueError('ZDTaichu5.1 requires video_pruning_rate=0.')
    if getattr(hf_config.llm_config, 'mtp_num_hidden_layers', 0):
        raise ValueError('ZDTaichu5.1 currently requires MTP=0.')
    decoder_config = deepcopy(hf_config)
    decoder_config.model_type = 'qwen3_5'
    result = hf_to_mcore_config(decoder_config)
    result.update(hf_model_type='zdtaichu5_1', hf_config=hf_config)
    layers = hf_config.llm_config.layer_types
    if len(layers) != result['num_layers'] or any(t not in {'linear_attention', 'full_attention'} for t in layers):
        raise ValueError('Invalid Qwen3.5 hybrid layer_types.')
    # MCore's pattern parser rejects whitespace, including str(list)'s spaces.
    result['linear_attention_freq'] = json.dumps([int(t == 'linear_attention') for t in layers], separators=(',', ':'))
    return result


class ZDTaichu51Bridge(Qwen3NextGDNBridgeMixin):
    hf_layers_prefix = 'language_model.model.layers'
    hf_embed_key = 'language_model.model.embed_tokens.weight'
    hf_final_layernorm_key = 'language_model.model.norm.weight'
    hf_lm_head_key = 'language_model.lm_head.weight'


class ZDTaichu51Vit(HuggingFaceVit):
    module_mapping = {'vision_model': 'vision_model', 'mlp1': 'mlp1'}
    _vision_tower = ['vision_model']
    _aligner = ['mlp1']

    def prepare_attn_impl(self):
        # The checkpoint-owned timm RADIO tower selects its own attention implementation.
        pass

    def prepare_model(self, hf_config):
        model_cls = get_class_from_dynamic_module(hf_config.auto_map['AutoModelForCausalLM'], hf_config.name_or_path)
        modeling = importlib.import_module(model_cls.__module__)
        self.feature_utils = importlib.import_module(model_cls.__module__.rsplit('.', 1)[0] + '.vision_features')
        self.model_cls = model_cls
        self.vision_model = modeling.RADIOModel(hf_config.vision_config)
        self.vision_model.radio_model.make_preprocessor_external()
        self.patch_size = hf_config.patch_size
        self.downsample_ratio = hf_config.downsample_ratio
        self.ps_version = hf_config.ps_version
        dim = hf_config.vit_hidden_size * int(1 / self.downsample_ratio)**2
        self.mlp1 = nn.Sequential(
            modeling.RMSNorm(dim, eps=1e-5),
            nn.Linear(dim, hf_config.projector_hidden_size, bias=False),
            modeling.SquaredReLU(),
            nn.Linear(hf_config.projector_hidden_size, hf_config.llm_config.hidden_size, bias=False),
        ).to(self.config.params_dtype)
        self.vision_model.to(self.config.params_dtype)
        if getattr(self.config, 'vit_gradient_checkpointing', False):
            self.vision_model.model.set_grad_checkpointing(enable=True)

    def pixel_shuffle(self, value, scale_factor=0.5):
        return self.model_cls.pixel_shuffle(self, value, scale_factor)

    def get_inputs_embeds(self, inputs_embeds, **kwargs):
        ids = kwargs['input_ids']
        types = kwargs.get('mm_token_type_ids')
        result = inputs_embeds
        parameter = next(self.vision_model.parameters())
        for kind, token_id, values, grid, extract, dummy_shape in (
            ('image', self.hf_config.img_context_token_id, kwargs.get('pixel_values'), kwargs.get('image_grid_thw'),
             self.feature_utils.extract_image_features, (3, 32, 32)),
            ('video', self.hf_config.video_context_token_id, kwargs.get('pixel_values_videos'),
             kwargs.get('video_grid_thw'), self.feature_utils.extract_video_features, (2, 3, 32, 32)),
        ):
            mask = ids == token_id
            if types is not None and not torch.equal(types == (1 if kind == 'image' else 2), mask):
                raise ValueError(f'{kind} token types disagree with placeholders.')
            if values is None:
                if mask.any():
                    raise ValueError(f'{kind} placeholders require pixel inputs.')
                # Exercise both patch embedders on every rank, including pure-text batches.
                dummy = torch.zeros(dummy_shape, device=parameter.device, dtype=parameter.dtype)
                result = result + extract(self, [dummy]).mean().to(result.device, result.dtype) * 0.
                continue
            features = extract(self, values)
            expected = None if grid is None else int(grid.prod(-1).sum()) // 4
            if features.shape[0] != int(mask.sum()) or expected != features.shape[0]:
                raise ValueError(f'{kind} features, grids and placeholder counts must agree.')
            result = result.masked_scatter(
                mask.unsqueeze(-1).expand_as(result), features.to(result.device, result.dtype))
        return result


register_model(
    ModelMeta(
        'zdtaichu5_1', ['zdtaichu5_1'], bridge_cls=ZDTaichu51Bridge, visual_cls=ZDTaichu51Vit, loader=Qwen3NextLoader))
