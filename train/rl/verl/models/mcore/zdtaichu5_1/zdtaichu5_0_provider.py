# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""
Model provider for ZDTaichu5.0.

ZDTaichu5.0 pairs the C-RADIOv4-H vision encoder with a Qwen3.5
hybrid language model (Gated DeltaNet + Gated Attention in a 3:1 ratio).

One provider supports 2B, 4B and 9B through the HF llm_config.
The values below are the 9B defaults:

  ``ZDTaichu5_0_ModelProvider``
      32 layers: 8 × (3 GDN + 1 Attention)
      hidden=4096, intermediate=12288
      GDN: 16 QK heads, 32 V heads, head_dim=128
      Gated Attention: 16 Q heads, 4 KV heads, head_dim=256
      Vision: C-RADIOv4-H (ViT-H/16, 653 M), patch=16, force_image_size=512
      mRoPE sections [11, 11, 10], rope_theta=10_000_000, partial_rotary_factor=0.25

More variants can be added as additional ``@dataclass`` providers following
the same pattern.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

from megatron.core.models.gpt import GPTModel as MCoreGPTModel
from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
    get_transformer_block_with_experimental_attention_variant_spec,
)
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules

from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention import Qwen3VLSelfAttention
from megatron.bridge.models.qwen_vl.qwen35_vl_provider import _patch_standard_attention_specs

from .modeling_zdtaichu5_0 import ZDTaichu5_0_Model
from megatron.core.transformer.enums import AttnBackend

@dataclass
class ZDTaichu5_0_ModelProvider(GPTModelProvider):
    """
    Model provider for ZDTaichu5.0 2B, 4B and 9B (dense variants).

    Architecture summary
    --------------------
    LLM defaults (Qwen3.5 hybrid, 9B; the bridge reads each size from llm_config):
      - 32 layers in 8 groups of (3 GDN + 1 Gated Attention)
      - hidden_size=4096, intermediate_size=12288
      - GDN: linear_num_key_heads=16, linear_num_value_heads=32, head_dim=128
      - Gated Attention: num_attention_heads=16, num_query_groups=4, head_dim=256
      - RoPE: rope_theta=10_000_000, partial_rotary_factor=0.25
      - mRoPE sections [11, 11, 10]  (temporal, height, width)

    Vision encoder (C-RADIOv4-H):
      - ViT-H/16, 653 M params; output feature dim = 1280
      - Loaded as a replicated HF AutoModel on every TP rank
      - Tile size: 512 px; pixel-shuffle downsample_ratio=0.5
        → tile tokens: (512//16)*0.5 = 16, so 16×16 = 256 tokens / tile

    Projector (mlp1):
      - RMSNorm(5120) → Linear(5120→20480) → SquaredReLU → Linear(20480→4096)
      - The two linear layers are replicated across tensor-parallel ranks

    Special token IDs (Qwen3.5 vocabulary, vocab_size=248320):
      - <|image_pad|>  = 248056
      - <|video_pad|>  = 248057
      - <|vision_start|> = 248053
      - <|vision_end|>   = 248054
    """

    # =========================================================================
    # Hybrid architecture (Qwen3.5 / Qwen3-Next style)
    # =========================================================================
    transformer_layer_spec: ModuleSpec | Callable[["GPTModelProvider"], ModuleSpec] = (
        get_transformer_block_with_experimental_attention_variant_spec
    )
    layernorm_zero_centered_gamma: bool = True
    attention_output_gate: bool = True
    experimental_attention_variant: str = "gated_delta_net"
    # Every 4th layer (0-indexed 3, 7, 11, …) is full attention; the rest GDN.
    linear_attention_freq: int | list[int] = 4
    attention_backend: AttnBackend = AttnBackend.flash

    # --- Gated DeltaNet (GDN) head counts ---
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32   # 9B: 32 value heads (≠ Qwen3.5-27B's 48)

    # =========================================================================
    # Common LLM parameters (9B defaults)
    # =========================================================================
    normalization: str = "RMSNorm"
    gated_linear_unit: bool = True
    add_bias_linear: bool = False
    add_qkv_bias: bool = False
    qk_layernorm: bool = True
    # head_dim for Gated Attention: 256 (stored in kv_channels)
    kv_channels: int | None = 256
    # num_key_value_heads for Gated Attention
    num_query_groups: int = 4
    hidden_dropout: float = 0.0
    attention_dropout: float = 0.0
    attention_softmax_in_fp32: bool = True
    rotary_base: float = 10_000_000.0
    rotary_percent: float = 0.25          # partial_rotary_factor
    seq_length: int = 262144              # max_position_embeddings

    # =========================================================================
    # VL-specific parameters
    # =========================================================================
    vision_config: Any = field(default=None)
    position_embedding_type: str = "mrope"
    # mRoPE section sizes for [temporal, height, width] channels.
    # With partial_rotary_factor=0.25 and head_dim=256: rotary_dim = 64,
    # per-channel pairs = 32; sections [11, 11, 10] sum to 32.
    mrope_section: List[int] = field(default_factory=lambda: [11, 11, 10])
    apply_rotary_pos_emb_in_fp32: bool = False

    # Vision token IDs (Qwen3.5 vocabulary)
    img_context_token_id: int = 248056   # <|image_pad|>
    video_context_token_id: int = 248057  # <|video_pad|>
    vision_start_token_id: int = 248053  # <|vision_start|>
    vision_end_token_id: int = 248054    # <|vision_end|>
    bos_token_id: int = 248040
    eos_token_id: int = 248044

    # C-RADIOv4-H / tiling parameters
    vit_hidden_size: int = 1280          # ViT-H output feature dim
    projector_hidden_size: int = 20480   # mlp1 intermediate dim
    downsample_ratio: float = 0.5        # pixel-shuffle spatial factor
    force_image_size: int = 512          # tile side length in pixels
    ps_version: str = "v2"
    patch_size: int = 16

    language_max_sequence_length: int = 2048
    scatter_embedding_sequence_parallel: bool = False

    # =========================================================================
    # Fine-tuning freeze flags
    # =========================================================================
    freeze_language_model: bool = False
    freeze_vision_model: bool = False
    freeze_vision_projection: bool = False

    # =========================================================================
    # Performance
    # =========================================================================
    bias_activation_fusion: bool = True
    hetereogenous_dist_checkpoint: bool = True

    # =========================================================================
    # Multi-Token Prediction (MTP)
    # =========================================================================
    # MTP adds a small extra head that predicts the *next-next* token in
    # parallel with the standard next-token head, sharing the embedding and
    # lm_head with the main decoder.  Each MTP layer is a full-attention
    # transformer block (no GDN) with these extra weights:
    #   mtp.layers.{i}.eh_proj         Linear(2H → H)        [combine fc]
    #   mtp.layers.{i}.enorm           RMSNorm(H)            [pre-fc embed norm]
    #   mtp.layers.{i}.hnorm           RMSNorm(H)            [pre-fc hidden norm]
    #   mtp.final_layernorms.{i}       RMSNorm(H)            [pre-lm_head norm]
    #   mtp.layers.{i}.transformer_layer.*  (standard self-attn + MLP block)
    #
    # When mtp_num_layers is None or 0, no MTP module is built and the bridge
    # registers no MTP mappings.  When mtp_num_layers > 0, the source HF
    # checkpoint MUST contain matching mtp.* weights (the build script enforces
    # this at checkpoint-construction time).
    mtp_num_layers: Optional[int] = None
    mtp_loss_scaling_factor: float = 0.1

    def __post_init__(self):
        super().__post_init__()

    def provide(
        self,
        pre_process: bool = True,
        post_process: bool = True,
        vp_stage=None,
    ) -> ZDTaichu5_0_Model:
        """
        Instantiate a ``ZDTaichu5_0_Model`` for distributed training.

        Builds the hybrid transformer block spec, selectively patches only the
        full-attention layer specs with ``Qwen3VLSelfAttention`` (for M-RoPE),
        then constructs the VLM with the C-RADIOv4-H encoder, projector and
        Qwen3.5 hybrid language model.
        """
        from megatron.bridge.models.gpt_provider import mtp_block_spec    # NEW
        
        block_spec = get_transformer_block_with_experimental_attention_variant_spec(
            self,
            vp_stage=vp_stage,
        )
        # Patch only the standard Gated-Attention layers — GDN layers are left
        # untouched.  The same helper is used by Qwen35VLModelProvider.
        _patch_standard_attention_specs(block_spec, Qwen3VLSelfAttention)

        model = ZDTaichu5_0_Model(
            language_transformer_config=self,
            language_transformer_layer_spec=block_spec,
            hf_vision_config=self.vision_config,
            vit_hidden_size=self.vit_hidden_size,
            projector_hidden_size=self.projector_hidden_size,
            downsample_ratio=self.downsample_ratio,
            force_image_size=self.force_image_size,
            img_context_token_id=self.img_context_token_id,
            video_context_token_id=self.video_context_token_id,
            ps_version=self.ps_version,
            pre_process=pre_process,
            post_process=post_process,
            pg_collection=self._pg_collection,
            mtp_block_spec=mtp_block_spec(self, vp_stage=vp_stage),         # NEW
        )

        if self.freeze_language_model or self.freeze_vision_model or self.freeze_vision_projection:
            model.freeze(
                freeze_language_model=self.freeze_language_model,
                freeze_vision_model=self.freeze_vision_model,
                freeze_vision_projection=self.freeze_vision_projection,
            )

        return model

    def provide_language_model(
        self,
        pre_process: bool = True,
        post_process: bool = True,
        vp_stage=None,
    ) -> MCoreGPTModel:
        """Instantiate the language model component only (no vision encoder)."""
        return GPTModelProvider.provide(
            self, pre_process=pre_process, post_process=post_process, vp_stage=vp_stage
        )