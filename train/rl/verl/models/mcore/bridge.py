# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

from collections.abc import Mapping

try:
    from megatron.bridge import AutoBridge
except ImportError:
    # `pip install verl[mcore]` or
    print("Megatron-Bridge package not found. Please install Megatron-Bridge with `pip install megatron-bridge`")
    raise

try:
    from megatron.bridge.training.utils.train_utils import LinearForLastLayer, freeze_moe_router, make_value_model
except ImportError:
    # Megatron-Bridge v0.4.x no longer exposes these verl compatibility helpers
    # from train_utils. Actor/ref language-model training does not need them, but
    # value-model and MoE-router callbacks should fail with a focused message.
    class LinearForLastLayer:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "LinearForLastLayer is not available in the installed Megatron-Bridge. "
                "Use a Megatron-Bridge version that provides it before enabling value-model training."
            )

    def make_value_model(*args, **kwargs):  # type: ignore[no-redef]
        raise ImportError(
            "make_value_model is not available in the installed Megatron-Bridge. "
            "Use a Megatron-Bridge version that provides it before enabling value-model training."
        )

    def freeze_moe_router(*args, **kwargs):  # type: ignore[no-redef]
        raise ImportError(
            "freeze_moe_router is not available in the installed Megatron-Bridge. "
            "Use a Megatron-Bridge version that provides it before enabling MoE router freezing."
        )

try:
    from megatron.bridge.training.utils.config_utils import create_ddp_config
except ImportError:
    def create_ddp_config(
        wrap_with_ddp: bool = True,
        use_distributed_optimizer: bool = True,
        use_megatron_fsdp: bool = False,
        overrides: Mapping[str, object] | None = None,
        finalize: bool = True,
    ) -> object | None:
        """Create a finalized Bridge DDP config for official Megatron-Bridge 0.4.x."""
        if not wrap_with_ddp:
            return None

        from megatron.bridge.training.config import DistributedDataParallelConfig

        ddp_config = {
            "use_distributed_optimizer": use_distributed_optimizer,
        }
        if use_megatron_fsdp:
            ddp_config.update(
                {
                    "use_distributed_optimizer": True,
                    "check_for_nan_in_grad": True,
                    "use_megatron_fsdp": True,
                    "data_parallel_sharding_strategy": "optim_grads_params",
                    "overlap_grad_reduce": True,
                }
            )
        ddp_config.update(overrides or {})

        config = DistributedDataParallelConfig(**ddp_config)
        if finalize:
            config.finalize()
        return config


__all__ = [
    "AutoBridge",
    "LinearForLastLayer",
    "create_ddp_config",
    "freeze_moe_router",
    "make_value_model",
]
