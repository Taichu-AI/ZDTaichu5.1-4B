"""Verify built-in ZDTaichu5.1 Megatron-Bridge plugin registration and DDP fallback."""

import importlib
import sys
from types import ModuleType

import pytest


def test_builtin_zdtaichu5_1_registers_into_megatron_bridge(monkeypatch):
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.conversion.model_bridge import get_model_bridge

    from verl.utils.import_utils import import_external_libs

    # Simulate official megatron-bridge 0.4.0 without custom zdtaichu5_0/5_1 subpackages.
    for mod in list(sys.modules):
        if mod.startswith(
            (
                "megatron.bridge.models.zdtaichu5_0",
                "megatron.bridge.models.zdtaichu5_1",
                "verl.models.mcore.zdtaichu5_1",
            )
        ):
            monkeypatch.delitem(sys.modules, mod, raising=False)
    monkeypatch.setitem(sys.modules, "megatron.bridge.models.zdtaichu5_0", None)
    monkeypatch.setitem(sys.modules, "megatron.bridge.models.zdtaichu5_1", None)

    import_external_libs("verl.models.mcore.zdtaichu5_1")

    from verl.models.mcore.zdtaichu5_1 import (
        ZDTaichu5_1_Bridge,
        ZDTaichu5_1_ModelProvider,
    )

    bridge = get_model_bridge("ZDTaichu5_1_ForConditionalGeneration")
    assert isinstance(bridge, ZDTaichu5_1_Bridge)
    assert bridge.PROVIDER_CLASS is ZDTaichu5_1_ModelProvider
    assert bridge.MODEL_TYPE == "zdtaichu5_1"


def test_create_ddp_config_fallback_without_bridge_helper(monkeypatch):
    pytest.importorskip("megatron.bridge")
    import verl.models.mcore.bridge as verl_bridge

    # Simulate official megatron-bridge 0.4.0 where config_utils has no create_ddp_config.
    fake_config_utils = ModuleType("megatron.bridge.training.utils.config_utils")
    monkeypatch.setitem(
        sys.modules, "megatron.bridge.training.utils.config_utils", fake_config_utils
    )
    reloaded = importlib.reload(verl_bridge)
    try:
        assert reloaded.create_ddp_config(wrap_with_ddp=False) is None
        cfg = reloaded.create_ddp_config(
            wrap_with_ddp=True,
            use_distributed_optimizer=True,
            overrides={"overlap_grad_reduce": True},
        )
        assert cfg is not None
        assert cfg.use_distributed_optimizer is True
        assert cfg.overlap_grad_reduce is True
    finally:
        monkeypatch.undo()
        importlib.reload(verl_bridge)
