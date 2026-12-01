# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""vLLM plugin entry point for QuantSuite."""

import os
from importlib import import_module

from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend


_registered = False
_ATTENTION_BACKEND_ENV = "QUANT_SUITE_ATTN_BACKEND"
_MHA_BACKEND = "quant_suite_vllm.attention.backend.QuantSuiteAttentionBackend"
_MLA_BACKEND = "quant_suite_vllm.attention.mla.backend.QuantSuiteMLAAttentionBackend"
_MUSE_SPARK_ARCHITECTURE = "MuseSparkForConditionalGeneration"
_UPSTREAM_MUSE_SPARK_MODULE = "vllm.models.muse_spark"
_MUSE_SPARK_OPEN_MODULE = "quant_suite_vllm.models.muse_spark_open"


def register_attention_backend() -> None:
    """Register the selected QuantSuite implementation as vLLM's CUSTOM backend."""
    backend = (
        _MLA_BACKEND
        if os.environ.get(_ATTENTION_BACKEND_ENV) == "CUSTOM_MLA"
        else _MHA_BACKEND
    )
    register_backend(AttentionBackendEnum.CUSTOM, backend)


def _register_muse_spark_open_model() -> None:
    """Let vLLM's Muse Spark Open model accept ``QuantSuiteConfig``.

    Points the ``MuseSparkForConditionalGeneration`` registry entry at
    ``quant_suite_vllm.models.muse_spark_open``, whose model class routes
    recipe-matched expert layers to the QuantSuite MoE method; with any other
    quantization config it behaves as vLLM's class. The registry entry stays
    lazy, so the model is imported only when vLLM loads the architecture.
    Nothing changes on a non-CUDA platform, on a vLLM without the
    architecture, or when another plugin already replaced the entry.
    """
    model_registry = import_module("vllm.model_executor.models").ModelRegistry
    entry = model_registry.models.get(_MUSE_SPARK_ARCHITECTURE)
    if getattr(entry, "module_name", None) != _UPSTREAM_MUSE_SPARK_MODULE:
        return
    if not import_module("vllm.platforms").current_platform.is_cuda():
        return
    model_registry.register_model(
        _MUSE_SPARK_ARCHITECTURE,
        f"{_MUSE_SPARK_OPEN_MODULE}:{_MUSE_SPARK_ARCHITECTURE}",
    )


def register() -> None:
    """Register the ``quant_suite`` quantization method and its vLLM hooks.

    Resolves the recipe runtime by importing
    ``quant_suite_recipe.runtime_provider``, imports ``QuantSuiteConfig`` (which
    registers the method), selects the ``CUSTOM`` attention backend
    implementation, installs the KDA adapters and lets vLLM's Muse Spark Open
    model accept the method.
    Idempotent; vLLM calls it through the ``vllm.general_plugins`` entry point.
    """
    global _registered
    if _registered:
        return

    import_module("quant_suite_recipe.runtime_provider")
    quant_config = import_module("quant_suite_vllm.quant_config")
    register_attention_backend()
    import_module("quant_suite_vllm.kda").register_kda_quant_method(
        quant_config.QuantSuiteConfig
    )
    _register_muse_spark_open_model()
    _registered = True


__all__ = ["register", "register_attention_backend"]
