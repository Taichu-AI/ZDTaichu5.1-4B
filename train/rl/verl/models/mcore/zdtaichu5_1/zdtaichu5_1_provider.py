"""Training provider for the ZDTaichu5.1 whole-image branch."""

from dataclasses import dataclass

from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
    get_transformer_block_with_experimental_attention_variant_spec,
)

from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.attention import Qwen3VLSelfAttention
from megatron.bridge.models.qwen_vl.qwen35_vl_provider import _patch_standard_attention_specs
from .zdtaichu5_0_provider import ZDTaichu5_0_ModelProvider

from .modeling_zdtaichu5_1 import ZDTaichu5_1_Model


@dataclass
class ZDTaichu5_1_ModelProvider(ZDTaichu5_0_ModelProvider):
    """Build the whole-image model using the existing hybrid decoder spec."""

    image_resolution_mode: str = "nemotron_dynamic"

    def provide(
        self,
        pre_process: bool = True,
        post_process: bool = True,
        vp_stage=None,
    ) -> ZDTaichu5_1_Model:
        """
        Instantiate a ``ZDTaichu5_1_Model`` for distributed training.

        Builds the hybrid transformer block spec, selectively patches only the
        full-attention layer specs with ``Qwen3VLSelfAttention`` (for M-RoPE),
        then constructs the VLM with the C-RADIOv4-H encoder, projector and
        Qwen3.5 hybrid language model.
        """
        if self.context_parallel_size != 1 or self.pipeline_model_parallel_size != 1:
            raise NotImplementedError("The ZDTaichu5.1 image/video branch currently requires CP=PP=1")
        from megatron.bridge.models.gpt_provider import mtp_block_spec  # NEW

        block_spec = get_transformer_block_with_experimental_attention_variant_spec(
            self,
            vp_stage=vp_stage,
        )
        # Patch only the standard Gated-Attention layers — GDN layers are left
        # untouched.  The same helper is used by Qwen35VLModelProvider.
        _patch_standard_attention_specs(block_spec, Qwen3VLSelfAttention)

        model = ZDTaichu5_1_Model(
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
            mtp_block_spec=mtp_block_spec(self, vp_stage=vp_stage),  # NEW
        )

        if self.freeze_language_model or self.freeze_vision_model or self.freeze_vision_projection:
            model.freeze(
                freeze_language_model=self.freeze_language_model,
                freeze_vision_model=self.freeze_vision_model,
                freeze_vision_projection=self.freeze_vision_projection,
            )

        if self.freeze_vision_model:
            model.vision_model.model.set_grad_checkpointing(enable=False)
        return model
