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
Megatron Bridge for ZDTaichu5.0.

This module registers ``ZDTaichu5_0_Bridge``, which converts weights
between the HuggingFace ``ZDTaichu5_0_ForConditionalGeneration`` checkpoint format and the
Megatron-Core ``ZDTaichu5_0_Model``.

Key differences from the Qwen3.5-VL bridges
--------------------------------------------

Config structure
    Qwen3.5-VL  uses ``hf_config.text_config`` for the language model config.
    ZDTaichu5.0  uses ``hf_config.llm_config``.

HF key prefixes
    Qwen3.5-VL  LLM keys: ``model.language_model.*``
    ZDTaichu5.0  LLM keys: ``language_model.model.*``

    Qwen3.5-VL  LM head : ``lm_head.weight``
    ZDTaichu5.0  LM head : ``language_model.lm_head.weight``

    Qwen3.5-VL  vision  : ``model.visual.*`` (Qwen ViT)
    ZDTaichu5.0  vision  : ``vision_model.*``  (C-RADIOv4-H, replicated HF module)

Projector keys
    ZDTaichu5.0 adds three projector weights absent in Qwen3.5-VL:

        HF key              Megatron key                  Mapping class
        ──────────────────  ────────────────────────────  ─────────────────────
        mlp1.0.weight       mlp1.norm.weight              RMSNorm2ZeroCenteredRMSNormMapping
        mlp1.1.weight       mlp1.linear_fc1.weight        AutoMapping (col-parallel)
        mlp1.3.weight       mlp1.linear_fc2.weight        AutoMapping (row-parallel)

Vision model
    C-RADIOv4-H is stored as a replicated HF module under ``vision_model.*``.
    All its parameters are replicated across TP ranks, so the bridge maps them
    with ``ReplicatedMapping`` using a wildcard glob.

Hybrid LLM layers  (identical to Qwen35VLBridge dense)
    - Full attention layers  (every 4th, interval=4):
        QKV: ``QKVMapping``
        output norm: fused into ``mlp.linear_fc1.layer_norm_weight``
        projector: ``linear_proj.weight``
        QK norms: ``q_layernorm`` / ``k_layernorm``
    - GDN layers (the other 3 out of 4):
        conv1d: ``GDNConv1dMapping``
        in_proj: ``GDNLinearMappingSeparate``  (4 separate HF tensors → 1 Megatron tensor)
        out_norm: ``RMSNorm2ZeroCenteredRMSNormMapping``
        out_proj: ``AutoMapping``
        A_log, dt_bias: ``AutoMapping``

Usage
-----
    >>> from megatron.bridge import AutoBridge
    >>> bridge = AutoBridge.from_hf_pretrained("nvidia/ZDTaichu5.0-9B")
    >>> provider = bridge.to_megatron_provider()
"""

import logging
import json
from pathlib import Path

import torch

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    ConcatenatedQKVMapping,
    GatedMLPMapping,
    GDNConv1dMapping,
    GDNLinearMappingSeparate,
    QKVMapping,
    ReplicatedMapping,
    RMSNorm2ZeroCenteredRMSNormMapping,
)
from megatron.bridge.models.hf_pretrained.vlm import PreTrainedVLM

from .modeling_zdtaichu5_0 import ZDTaichu5_0_Model
from .zdtaichu5_0_provider import ZDTaichu5_0_ModelProvider

from megatron.bridge.models.conversion.model_bridge import HFWeightTuple

logger = logging.getLogger(__name__)

_ZDTAICHU5_0_HF_CLASS_NAME = "ZDTaichu5_0_ForConditionalGeneration"

def _build_mtp_mappings(mtp_num_layers: int) -> list:
    """
    Build the parameter mappings for the MTP (Multi-Token Prediction) head.

    Megatron-Core's ``MultiTokenPredictionBlock`` carries four tensors per
    layer that the HF checkpoint stores once at module level:

        HF (one set, regardless of layer count)
            language_model.mtp.fc.weight
            language_model.mtp.pre_fc_norm_embedding.weight
            language_model.mtp.pre_fc_norm_hidden.weight
            language_model.mtp.norm.weight

        Megatron (per layer i)
            language_model.mtp.layers.{i}.eh_proj.weight
            language_model.mtp.layers.{i}.enorm.weight
            language_model.mtp.layers.{i}.hnorm.weight
            language_model.mtp.final_layernorms.{i}.weight

    Each MTP layer's transformer block follows the same layout as a regular
    full-attention decoder layer (q/k/v merged, gate+up merged, QK-norm, etc.).

    For mtp_num_layers > 1, the four module-level HF tensors are *replicated*
    across all MTP layers — every Megatron layer i reads the same HF tensor.
    This matches the build script's behaviour, which writes each module-level
    tensor exactly once.

    Args:
        mtp_num_layers: number of MTP layers configured.

    Returns:
        List of mapping objects (AutoMapping / QKVMapping / GatedMLPMapping).
    """
    if mtp_num_layers <= 0:
        return []

    mappings: list = []

    # ── Per-MTP-layer transformer block (full attention, no GDN) ───────────
    # The wildcard '*' captures the MTP layer index.
    mtp_layer_pairs = {
        # Pre-attention RMSNorm fused into linear_qkv
        "language_model.mtp.layers.*.transformer_layer.self_attention.linear_qkv.layer_norm_weight":
            "language_model.mtp.layers.*.input_layernorm.weight",
        # Pre-MLP RMSNorm fused into linear_fc1
        "language_model.mtp.layers.*.transformer_layer.mlp.linear_fc1.layer_norm_weight":
            "language_model.mtp.layers.*.post_attention_layernorm.weight",
        # Output projection
        "language_model.mtp.layers.*.transformer_layer.self_attention.linear_proj.weight":
            "language_model.mtp.layers.*.self_attn.o_proj.weight",
        # QK norms (per-head dim, RMSNorm)
        "language_model.mtp.layers.*.transformer_layer.self_attention.q_layernorm.weight":
            "language_model.mtp.layers.*.self_attn.q_norm.weight",
        "language_model.mtp.layers.*.transformer_layer.self_attention.k_layernorm.weight":
            "language_model.mtp.layers.*.self_attn.k_norm.weight",
        # MLP down-projection
        "language_model.mtp.layers.*.transformer_layer.mlp.linear_fc2.weight":
            "language_model.mtp.layers.*.mlp.down_proj.weight",
    }
    for megatron_param, hf_param in mtp_layer_pairs.items():
        mappings.append(AutoMapping(megatron_param=megatron_param, hf_param=hf_param))

    # QKV merge for MTP layer self-attention
    mappings.append(
        QKVMapping(
            megatron_param="language_model.mtp.layers.*.transformer_layer.self_attention.linear_qkv.weight",
            q="language_model.mtp.layers.*.self_attn.q_proj.weight",
            k="language_model.mtp.layers.*.self_attn.k_proj.weight",
            v="language_model.mtp.layers.*.self_attn.v_proj.weight",
        )
    )

    # Gate + up MLP merge for MTP layer
    mappings.append(
        GatedMLPMapping(
            megatron_param="language_model.mtp.layers.*.transformer_layer.mlp.linear_fc1.weight",
            gate="language_model.mtp.layers.*.mlp.gate_proj.weight",
            up="language_model.mtp.layers.*.mlp.up_proj.weight",
        )
    )

    # ── Module-level HF tensors → per-layer Megatron tensors ───────────────
    # HF stores these once; each Megatron MTP layer reads from the same HF
    # tensor.  We register a separate AutoMapping for each layer index rather
    # than using a wildcard, because the wildcard '*' on the Megatron side
    # would have nothing to match on the HF side (no '*' there).
    for i in range(mtp_num_layers):
        mappings.extend([
            AutoMapping(
                megatron_param=f"language_model.mtp.layers.{i}.eh_proj.weight",
                hf_param="language_model.mtp.fc.weight",
            ),
            AutoMapping(
                megatron_param=f"language_model.mtp.layers.{i}.enorm.weight",
                hf_param="language_model.mtp.pre_fc_norm_embedding.weight",
            ),
            AutoMapping(
                megatron_param=f"language_model.mtp.layers.{i}.hnorm.weight",
                hf_param="language_model.mtp.pre_fc_norm_hidden.weight",
            ),
            AutoMapping(
                megatron_param=f"language_model.mtp.final_layernorms.{i}.weight",
                hf_param="language_model.mtp.norm.weight",
            ),
        ])

    return mappings

@MegatronModelBridge.register_bridge(
    source=_ZDTAICHU5_0_HF_CLASS_NAME,
    target=ZDTaichu5_0_Model,
    provider=ZDTaichu5_0_ModelProvider,
    model_type="zdtaichu5_0",
)
class ZDTaichu5_0_Bridge(MegatronModelBridge):
    """
    Megatron Bridge for ZDTaichu5.0.

    Converts between:
      - HF ``ZDTaichu5_0_ForConditionalGeneration`` checkpoint (``ZDTaichu5_0_Config``)
      - Megatron ``ZDTaichu5_0_Model`` (``ZDTaichu5_0_ModelProvider``)

    Weight categories handled
    -------------------------
    1. **LLM embeddings & output** — word embeddings, final layernorm, lm_head
    2. **Full attention layers**   — QKV (merged), q/k norms, output proj,
                                     pre-MLP layernorm (fused into linear_fc1),
                                     dense MLP (gate+up fused, down proj)
    3. **GDN layers**              — in_proj (4 HF tensors → 1 Megatron tensor),
                                     conv1d, out_norm (zero-centred γ), out_proj,
                                     A_log, dt_bias
    4. **Projector (mlp1)**        — RMSNorm (zero-centred γ), col-parallel Linear,
                                     row-parallel Linear
    5. **Vision encoder**          — all C-RADIOv4-H params replicated verbatim
    """

    # ------------------------------------------------------------------
    # provider_bridge
    # ------------------------------------------------------------------

    def provider_bridge(self, hf_pretrained: PreTrainedVLM) -> ZDTaichu5_0_ModelProvider:
        """
        Create a ``ZDTaichu5_0_ModelProvider`` from a HF pretrained model.

        ZDTaichu5.0 uses ``hf_config.llm_config`` (not ``text_config``) for the
        language model sub-configuration and ``hf_config.vision_config`` for the
        C-RADIOv4-H RADIOConfig.

        Args:
            hf_pretrained: Loaded HF ``ZDTaichu5_0_ForConditionalGeneration`` model.

        Returns:
            ``ZDTaichu5_0_ModelProvider`` populated from the HF config.
        """
        hf_config = hf_pretrained.config
        source = getattr(hf_pretrained, "model_name_or_path", None) or hf_config.name_or_path
        if source and not hf_config.vision_config.name_or_path:
            hf_config.vision_config.name_or_path = str(source)
        index = Path(source) / "model.safetensors.index.json" if source else None
        if index is not None and index.is_file():
            weights = json.loads(index.read_text())["weight_map"]
            if not any(k.startswith(("mtp.", "language_model.mtp.")) for k in weights):
                hf_config.llm_config.mtp_num_layers = 0
                hf_config.llm_config.mtp_num_hidden_layers = 0

        # ZDTaichu5.0 stores LLM config under llm_config, not text_config
        llm_config = hf_config.llm_config

        # hf_config_to_provider_kwargs reads common fields shared with GPTModelProvider
        # (vocab_size, hidden_size, num_layers, etc.) from llm_config.
        provider_kwargs = self.hf_config_to_provider_kwargs(llm_config)

        vision_config = hf_config.vision_config
        vision_config.torch_dtype = provider_kwargs.get("params_dtype", torch.bfloat16)

        provider = ZDTaichu5_0_ModelProvider(**provider_kwargs)

        # ── Common Qwen3 LLM settings ─────────────────────────────────────────
        provider.normalization = "RMSNorm"
        provider.gated_linear_unit = True
        provider.add_qkv_bias = getattr(llm_config, "attention_bias", False)
        provider.add_bias_linear = False
        provider.qk_layernorm = True
        provider.hidden_dropout = 0.0

        # ── Qwen3.5 hybrid architecture ───────────────────────────────────────
        provider.layernorm_zero_centered_gamma = True
        provider.attention_output_gate = True
        provider.experimental_attention_variant = "gated_delta_net"
        # full_attention_interval: every Nth layer is full attention (default 4)
        provider.linear_attention_freq = getattr(llm_config, "full_attention_interval", 4)
        # partial_rotary_factor stored under rope_parameters in ZDTaichu5.0 config
        rope_params = getattr(llm_config, "rope_parameters", {})
        if isinstance(rope_params, dict):
            provider.rotary_percent = rope_params.get("partial_rotary_factor", 0.25)
            # mRoPE sections: [temporal, height, width] channel sizes
            provider.mrope_section = rope_params.get("mrope_section", [11, 11, 10])
        else:
            provider.rotary_percent = getattr(rope_params, "partial_rotary_factor", 0.25)
            provider.mrope_section = getattr(rope_params, "mrope_section", [11, 11, 10])

        # ── GDN (Gated DeltaNet) parameters ─────────────────────────────────
        provider.linear_conv_kernel_dim = getattr(llm_config, "linear_conv_kernel_dim", 4)
        provider.linear_key_head_dim = getattr(llm_config, "linear_key_head_dim", 128)
        provider.linear_value_head_dim = getattr(llm_config, "linear_value_head_dim", 128)
        provider.linear_num_key_heads = getattr(llm_config, "linear_num_key_heads", 16)
        provider.linear_num_value_heads = getattr(llm_config, "linear_num_value_heads", 32)

        # ── VL-specific parameters ────────────────────────────────────────────
        provider.position_embedding_type = "mrope"
        provider.vision_config = vision_config
        provider.head_dim = getattr(llm_config, "head_dim", 256)
        provider.bos_token_id = getattr(llm_config, "bos_token_id", 248040)
        provider.eos_token_id = getattr(llm_config, "eos_token_id", 248044)

        # Special token IDs (top-level hf_config, not llm_config)
        provider.img_context_token_id = getattr(hf_config, "img_context_token_id", 248056)
        provider.video_context_token_id = getattr(hf_config, "video_context_token_id", 248057)
        provider.vision_start_token_id = getattr(hf_config, "img_start_token_id", 248053)
        provider.vision_end_token_id = getattr(hf_config, "img_end_token_id", 248054)

        # ── C-RADIOv4-H / projector geometry ─────────────────────────────────
        provider.force_image_size = getattr(hf_config, "force_image_size", 512)
        provider.downsample_ratio = getattr(hf_config, "downsample_ratio", 0.5)
        provider.vit_hidden_size = getattr(hf_config, "vit_hidden_size", 1280)
        provider.projector_hidden_size = getattr(hf_config, "projector_hidden_size", 20480)
        provider.ps_version = getattr(hf_config, "ps_version", "v2")
        
        # ── MTP (Multi-Token Prediction) ─────────────────────────────────────
        # The build script writes mtp_num_layers / mtp_loss_scaling_factor under
        # llm_config (matching where Qwen3-Next stores them).  When absent or
        # zero the bridge will skip MTP wiring entirely.
        mtp_num_layers = getattr(llm_config, "mtp_num_layers", None) or 0
        if mtp_num_layers > 0:
            provider.mtp_num_layers = mtp_num_layers
            provider.mtp_loss_scaling_factor = getattr(
                llm_config, "mtp_loss_scaling_factor", 0.1
            )
        else:
            provider.mtp_num_layers = None  # disables MTP module construction

        return provider

    # ------------------------------------------------------------------
    # mapping_registry
    # ------------------------------------------------------------------

    def mapping_registry(self) -> MegatronMappingRegistry:
        """
        Return the ``MegatronMappingRegistry`` for ZDTaichu5.0.

        HF key prefix conventions (from ``build_nemotron_qwen35_vl_checkpoint.py``)
        ---------------------------------------------------------------------------
        LLM embeddings : ``language_model.model.embed_tokens.weight``
        LLM layers     : ``language_model.model.layers.N.*``
        LLM final norm : ``language_model.model.norm.weight``
        LM head        : ``language_model.lm_head.weight``
        Vision encoder : ``vision_model.*``         (C-RADIOv4-H, replicated)
        Projector      : ``mlp1.0.weight``  (RMSNorm)
                         ``mlp1.1.weight``  (expand linear)
                         ``mlp1.3.weight``  (compress linear)

        Megatron naming mirrors the Qwen35VLBridge dense layout for the LLM
        decoder, and adds ``mlp1.*`` entries for the projector.
        """

        # =====================================================================
        # 1. Simple 1:1 parameter mappings
        # =====================================================================
        param_mappings = {
            # -----------------------------------------------------------------
            # LLM: embeddings and output
            # -----------------------------------------------------------------
            "language_model.embedding.word_embeddings.weight":
                "language_model.model.embed_tokens.weight",
            "language_model.output_layer.weight":
                "language_model.lm_head.weight",
            "language_model.decoder.final_layernorm.weight":
                "language_model.model.norm.weight",
            # -----------------------------------------------------------------
            # LLM: dense MLP  (pre-MLP layernorm fused into linear_fc1)
            # Same pattern as Qwen35VLBridge dense.
            # -----------------------------------------------------------------
            "language_model.decoder.layers.*.mlp.linear_fc1.layer_norm_weight":
                "language_model.model.layers.*.post_attention_layernorm.weight",
            "language_model.decoder.layers.*.mlp.linear_fc2.weight":
                "language_model.model.layers.*.mlp.down_proj.weight",
            # -----------------------------------------------------------------
            # LLM: full-attention layers (every 4th layer)
            # -----------------------------------------------------------------
            "language_model.decoder.layers.*.self_attention.linear_qkv.layer_norm_weight":
                "language_model.model.layers.*.input_layernorm.weight",
            "language_model.decoder.layers.*.self_attention.q_layernorm.weight":
                "language_model.model.layers.*.self_attn.q_norm.weight",
            "language_model.decoder.layers.*.self_attention.k_layernorm.weight":
                "language_model.model.layers.*.self_attn.k_norm.weight",
            "language_model.decoder.layers.*.self_attention.linear_proj.weight":
                "language_model.model.layers.*.self_attn.o_proj.weight",
            # -----------------------------------------------------------------
            # LLM: GDN layers (3 out of every 4 layers)
            # -----------------------------------------------------------------
            "language_model.decoder.layers.*.self_attention.in_proj.layer_norm_weight":
                "language_model.model.layers.*.input_layernorm.weight",
            "language_model.decoder.layers.*.self_attention.out_proj.weight":
                "language_model.model.layers.*.linear_attn.out_proj.weight",
            "language_model.decoder.layers.*.self_attention.A_log":
                "language_model.model.layers.*.linear_attn.A_log",
            "language_model.decoder.layers.*.self_attention.dt_bias":
                "language_model.model.layers.*.linear_attn.dt_bias",
        }

        mapping_list = []
        for megatron_param, hf_param in param_mappings.items():
            mapping_list.append(AutoMapping(megatron_param=megatron_param, hf_param=hf_param))

        AutoMapping.register_module_type("GatedDeltaNet", "column")

        # =====================================================================
        # 2. Special mappings requiring parameter transformation
        # =====================================================================
        mapping_list.extend(
            [
                # -------------------------------------------------------------
                # LLM: full-attention QKV (merge Q, K, V → QKV)
                # -------------------------------------------------------------
                QKVMapping(
                    megatron_param="language_model.decoder.layers.*.self_attention.linear_qkv.weight",
                    q="language_model.model.layers.*.self_attn.q_proj.weight",
                    k="language_model.model.layers.*.self_attn.k_proj.weight",
                    v="language_model.model.layers.*.self_attn.v_proj.weight",
                ),
                # -------------------------------------------------------------
                # LLM: dense MLP  (fuse gate_proj + up_proj → linear_fc1)
                # -------------------------------------------------------------
                GatedMLPMapping(
                    megatron_param="language_model.decoder.layers.*.mlp.linear_fc1.weight",
                    gate="language_model.model.layers.*.mlp.gate_proj.weight",
                    up="language_model.model.layers.*.mlp.up_proj.weight",
                ),
                # -------------------------------------------------------------
                # LLM: GDN conv1d (depthwise causal convolution)
                # -------------------------------------------------------------
                GDNConv1dMapping(
                    megatron_param="language_model.decoder.layers.*.self_attention.conv1d.weight",
                    hf_param="language_model.model.layers.*.linear_attn.conv1d.weight",
                ),
                # -------------------------------------------------------------
                # LLM: GDN in_proj
                # ZDTaichu5.0 / Qwen3.5 stores 4 separate tensors:
                #   in_proj_qkv  (qkv component)
                #   in_proj_z    (gate component)
                #   in_proj_b    (B component)
                #   in_proj_a    (A/dt component)
                # These are merged into one Megatron tensor via
                # GDNLinearMappingSeparate.
                # -------------------------------------------------------------
                GDNLinearMappingSeparate(
                    megatron_param="language_model.decoder.layers.*.self_attention.in_proj.weight",
                    qkv="language_model.model.layers.*.linear_attn.in_proj_qkv.weight",
                    z="language_model.model.layers.*.linear_attn.in_proj_z.weight",
                    b="language_model.model.layers.*.linear_attn.in_proj_b.weight",
                    a="language_model.model.layers.*.linear_attn.in_proj_a.weight",
                ),
                # -------------------------------------------------------------
                # LLM: GDN output norm (standard RMSNorm γ=1 → zero-centred γ=0)
                # -------------------------------------------------------------
                RMSNorm2ZeroCenteredRMSNormMapping(
                    "language_model.decoder.layers.*.self_attention.out_norm.weight",
                    "language_model.model.layers.*.linear_attn.norm.weight",
                ),
                # -------------------------------------------------------------
                # Projector: RMSNorm  (standard γ=1 → zero-centred γ=0)
                # HF: mlp1.0.weight  — ones-initialised standard RMSNorm
                # Megatron: mlp1.norm.weight — TENorm zero-centred γ
                # -------------------------------------------------------------
                #RMSNorm2ZeroCenteredRMSNormMapping(
                #    "mlp1.norm.weight",
                #    "mlp1.0.weight",
                #),
                # -------------------------------------------------------------
                # Projector: expand linear  (column-parallel)
                # HF: mlp1.1.weight  [20480, 5120]
                # Megatron: mlp1.linear_fc1.weight  (sharded along dim-0)
                # AutoMapping detects TEColumnParallelLinear and splits correctly.
                # -------------------------------------------------------------
                #AutoMapping(
                #    megatron_param="mlp1.linear_fc1.weight",
                #    hf_param="mlp1.1.weight",
                #),
                # -------------------------------------------------------------
                # Projector: compress linear  (row-parallel)
                # HF: mlp1.3.weight  [4096, 20480]
                # Megatron: mlp1.linear_fc2.weight  (sharded along dim-1)
                # AutoMapping detects TERowParallelLinear and splits correctly.
                # -------------------------------------------------------------
                #AutoMapping(
                #    megatron_param="mlp1.linear_fc2.weight",
                #    hf_param="mlp1.3.weight",
                #),
                # -------------------------------------------------------------
                # Vision encoder: C-RADIOv4-H  (all params replicated)
                # The entire vision_model sub-tree is stored in the checkpoint
                # under the "vision_model.*" prefix.  In Megatron the module is
                # also named vision_model and is replicated on every TP rank, so
                # we use a single wildcard ReplicatedMapping.
                # -------------------------------------------------------------
                ReplicatedMapping(
                    megatron_param="vision_model.**",
                    hf_param="vision_model.**",
                ),
            ]
        )
        
        mapping_list.append(
            ReplicatedMapping(
                megatron_param="mlp1.**",
                hf_param="mlp1.**",
            )
        )

        # =================================================================
        # MTP (Multi-Token Prediction) mappings
        #
        # MTP layers use standard full-attention (not GDN) and dense MLP.
        # Megatron VL prefix: language_model.mtp.*
        # HF prefix:          mtp.* (top-level, matches official Qwen3.5-VL)
        #
        # Layout per Megatron MTP layer:
        #   language_model.mtp.layers.{i}.eh_proj            <- Linear(2H -> H)
        #   language_model.mtp.layers.{i}.enorm              <- pre_fc_norm_embedding
        #   language_model.mtp.layers.{i}.hnorm              <- pre_fc_norm_hidden
        #   language_model.mtp.layers.{i}.final_layernorm    <- norm
        #   language_model.mtp.layers.{i}.mtp_model_layer.*  <- standard transformer
        # =================================================================
        mtp_param_mappings = {
            # Auxiliary projection + three MTP-level norms
            "language_model.mtp.layers.0.eh_proj.weight":
                "mtp.fc.weight",
            "language_model.mtp.layers.0.enorm.weight":
                "mtp.pre_fc_norm_embedding.weight",
            "language_model.mtp.layers.0.hnorm.weight":
                "mtp.pre_fc_norm_hidden.weight",
            "language_model.mtp.layers.0.final_layernorm.weight":
                "mtp.norm.weight",
            # Inner transformer block — pre-attn / pre-MLP layernorms (fused)
            "language_model.mtp.layers.0.mtp_model_layer.self_attention.linear_qkv.layer_norm_weight":
                "mtp.layers.0.input_layernorm.weight",
            "language_model.mtp.layers.0.mtp_model_layer.mlp.linear_fc1.layer_norm_weight":
                "mtp.layers.0.post_attention_layernorm.weight",
            # QK norms
            "language_model.mtp.layers.0.mtp_model_layer.self_attention.q_layernorm.weight":
                "mtp.layers.0.self_attn.q_norm.weight",
            "language_model.mtp.layers.0.mtp_model_layer.self_attention.k_layernorm.weight":
                "mtp.layers.0.self_attn.k_norm.weight",
            # Attention output projection
            "language_model.mtp.layers.0.mtp_model_layer.self_attention.linear_proj.weight":
                "mtp.layers.0.self_attn.o_proj.weight",
            # MLP down projection
            "language_model.mtp.layers.0.mtp_model_layer.mlp.linear_fc2.weight":
                "mtp.layers.0.mlp.down_proj.weight",
        }
        for megatron_param, hf_param in mtp_param_mappings.items():
            mapping_list.append(
                AutoMapping(megatron_param=megatron_param, hf_param=hf_param)
            )

        mapping_list.extend([
            # MTP QKV — merge HF's separate q/k/v_proj into Megatron's fused linear_qkv
            QKVMapping(
                megatron_param="language_model.mtp.layers.*.mtp_model_layer.self_attention.linear_qkv.weight",
                q="mtp.layers.*.self_attn.q_proj.weight",
                k="mtp.layers.*.self_attn.k_proj.weight",
                v="mtp.layers.*.self_attn.v_proj.weight",
            ),
            # MTP MLP — merge HF's separate gate/up_proj into Megatron's fused linear_fc1
            GatedMLPMapping(
                megatron_param="language_model.mtp.layers.*.mtp_model_layer.mlp.linear_fc1.weight",
                gate="mtp.layers.*.mlp.gate_proj.weight",
                up="mtp.layers.*.mlp.up_proj.weight",
            ),
        ])

        return MegatronMappingRegistry(*mapping_list)
    '''
    def stream_weights_megatron_to_hf(
        self,
        megatron_model,
        hf_pretrained,
        cpu: bool = True,
        show_progress: bool = True,
        conversion_tasks=None,
        merge_adapter_weights: bool = True,
    ):
        """
        Stream all Megatron weights to HF format, then append
        input_conditioner norm buffers that are absent from the Megatron
        model (never imported) but exist in the HF safetensors files.
        """
        # 1. Yield all normal weights via the standard path
        yield from super().stream_weights_megatron_to_hf(
            megatron_model,
            hf_pretrained,
            cpu=cpu,
            show_progress=show_progress,
            conversion_tasks=conversion_tasks,
            merge_adapter_weights=merge_adapter_weights
        )

        # 2. Append the two input_conditioner buffers directly from
        #    the HF safetensors source — they were never loaded into the
        #    Megatron model so we cannot recover them from megatron_model.
        _CONDITIONER_KEYS = [
            "vision_model.radio_model.input_conditioner.norm_mean",
            "vision_model.radio_model.input_conditioner.norm_std",
        ]

        hf_state = getattr(hf_pretrained, "state", None)
        if hf_state is None:
            return

        hf_keys = set(hf_state.source.get_all_keys())

        for key in _CONDITIONER_KEYS:
            if key not in hf_keys:
                print(f"[ZDTaichu5_0_Bridge] WARNING: {key} not found "
                      f"in HF safetensors, skipping.")
                continue

            tensor = hf_state[key]          # lazy-loaded from safetensors
            if cpu:
                tensor = tensor.cpu()
            yield HFWeightTuple(key, tensor)
            print(f"[ZDTaichu5_0_Bridge] Appended {key}: {tensor.shape} = {tensor}")
    '''
    def stream_weights_megatron_to_hf(
        self,
        megatron_model,
        hf_pretrained,
        cpu: bool = True,
        show_progress: bool = True,
        conversion_tasks=None,
        merge_adapter_weights: bool = True,
    ):
        """
        Stream all Megatron weights to HF format, then append:
        1. input_conditioner norm buffers absent from the Megatron model.
        2. (Conditional) MTP weights when the HF template expects them but the
            Megatron model was built without an MTP module (e.g. fine-tuned with
            mtp_num_layers=0). In that case the MTP tensors are copied verbatim
            from the source HF checkpoint, since they were never trained anyway.
        """
        # ── 1. Yield all normal weights via the standard path ───────────────
        yield from super().stream_weights_megatron_to_hf(
            megatron_model,
            hf_pretrained,
            cpu=cpu,
            show_progress=show_progress,
            conversion_tasks=conversion_tasks,
            merge_adapter_weights=merge_adapter_weights,
        )

        # `megatron_model` is a list[nn.Module] in Megatron-Bridge (one element
        # per pipeline-parallel stage / vp_stage); accept a single Module too
        # for forward-compatibility with simpler call sites.
        def _iter_named_params(model_or_list):
            if isinstance(model_or_list, (list, tuple)):
                for m in model_or_list:
                    yield from m.named_parameters()
            else:
                yield from model_or_list.named_parameters()

        extra_keys: list[str] = []

        # ── 2a. input_conditioner buffers (always replicated from HF) ───────
        extra_keys.extend([
            "vision_model.radio_model.input_conditioner.norm_mean",
            "vision_model.radio_model.input_conditioner.norm_std",
        ])

        # ── 2b. MTP weights (only when megatron model has no MTP module) ────
        cfg = getattr(hf_pretrained, "config", None)
        expected_mtp_layers = 0
        if cfg is not None:
            llm_cfg = getattr(cfg, "llm_config", None)
            if llm_cfg is not None:
                expected_mtp_layers = getattr(llm_cfg, "mtp_num_layers", 0) or 0

        has_mtp_in_megatron = any(
            "mtp" in name for name, _ in _iter_named_params(megatron_model)
        )

        if expected_mtp_layers > 0 and not has_mtp_in_megatron:
            extra_keys.extend([
                "mtp.fc.weight",
                "mtp.norm.weight",
                "mtp.pre_fc_norm_embedding.weight",
                "mtp.pre_fc_norm_hidden.weight",
            ])
            attn_subkeys = ["q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"]
            mlp_subkeys = ["gate_proj", "up_proj", "down_proj"]
            for i in range(expected_mtp_layers):
                extra_keys.append(f"mtp.layers.{i}.input_layernorm.weight")
                extra_keys.append(f"mtp.layers.{i}.post_attention_layernorm.weight")
                for p in attn_subkeys:
                    extra_keys.append(f"mtp.layers.{i}.self_attn.{p}.weight")
                for p in mlp_subkeys:
                    extra_keys.append(f"mtp.layers.{i}.mlp.{p}.weight")

            n_total = 4 + expected_mtp_layers * (2 + len(attn_subkeys) + len(mlp_subkeys))
            print(
                f"[ZDTaichu5_0_Bridge] MTP missing in Megatron model "
                f"(mtp_num_layers={expected_mtp_layers} expected); "
                f"copying {n_total} MTP tensors verbatim from source HF checkpoint."
            )

        # ── 3. Resolve and yield each extra key from the source HF state ────
        hf_state = getattr(hf_pretrained, "state", None)
        if hf_state is None:
            return

        hf_keys = set(hf_state.source.get_all_keys())

        for key in extra_keys:
            if key not in hf_keys:
                print(
                    f"[ZDTaichu5_0_Bridge] WARNING: {key} not found "
                    f"in HF safetensors, skipping."
                )
                continue
            tensor = hf_state[key]    # lazy-loaded from safetensors
            if cpu:
                tensor = tensor.cpu()
            yield HFWeightTuple(key, tensor)