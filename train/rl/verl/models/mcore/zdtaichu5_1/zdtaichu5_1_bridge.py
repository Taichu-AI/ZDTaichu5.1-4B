"""ZDTaichu5.1 registration; unchanged language/projector/vision tensor mapping."""

from dataclasses import fields

from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from .zdtaichu5_0_bridge import ZDTaichu5_0_Bridge

from .modeling_zdtaichu5_1 import ZDTaichu5_1_Model
from .zdtaichu5_1_provider import ZDTaichu5_1_ModelProvider


@MegatronModelBridge.register_bridge(
    source="ZDTaichu5_1_ForConditionalGeneration",
    target=ZDTaichu5_1_Model,
    provider=ZDTaichu5_1_ModelProvider,
    model_type="zdtaichu5_1",
)
class ZDTaichu5_1_Bridge(ZDTaichu5_0_Bridge):
    """Use the existing tensor mapping with the independent 5.1 provider."""

    ADDITIONAL_FILE_PATTERNS = ["video_preprocessor_config.json"]

    def provider_bridge(self, hf_pretrained):
        base = super().provider_bridge(hf_pretrained)
        provider = ZDTaichu5_1_ModelProvider(**{f.name: getattr(base, f.name) for f in fields(base) if f.init})
        for name, value in vars(base).items():
            if name not in {f.name for f in fields(base)}:
                setattr(provider, name, value)
        if getattr(hf_pretrained.config, "image_resolution_mode", None) != "nemotron_dynamic":
            raise ValueError("ZDTaichu5.1 requires the dynamic whole-image checkpoint")
        if getattr(hf_pretrained.config, "video_pruning_rate", 0.0) not in (None, 0, 0.0):
            raise ValueError("EVS video token pruning is disabled for ZDTaichu5.1 training")
        return provider
