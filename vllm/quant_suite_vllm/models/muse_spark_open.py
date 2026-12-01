# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Spark Open, accepting ``QuantSuiteConfig``.

The classes below subclass vLLM's NVIDIA implementation of the model
(``vllm.models.muse_spark.nvidia``). ``plugin.register()`` points vLLM's
registry entry for ``MuseSparkForConditionalGeneration`` at this module, so it
is imported only when vLLM loads that architecture. The subclasses differ from
vLLM's classes only when the engine's quantization config is a
``QuantSuiteConfig``:

- the model accepts the config, in addition to the configs vLLM's class lists;
- a routed-experts layer whose name matches a ``moe_recipe`` pattern gets a
  QuantSuite MoE method, which hands its unweighted GEMM2 rows to the layer's
  post-expert finalize (per-route RMSNorm, then the weighted top-k reduction);
- every other routed-experts layer keeps vLLM's own method.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from quant_suite_vllm.moe.method import QuantSuiteMoEMethod
from quant_suite_vllm.quant_config import QuantSuiteConfig
from vllm.model_executor.layers.fused_moe import FusedMoEConfig, FusedMoEMethodBase

# pyrefly: ignore [missing-import]
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

# pyrefly: ignore [missing-import]
from vllm.models.muse_spark.nvidia import (
    model as _model,
    multimodal as _multimodal,
    muse_moe_runner as _muse_moe_runner,
)


class _PostExpertFinalizeMoEMethod(QuantSuiteMoEMethod):
    """QuantSuite MoE method whose GEMM2 rows go to the post-expert finalize.

    vLLM's Muse Spark Open MoE runner assigns the layer's finalize to
    ``muse_post_expert_finalize`` when it is built; the method passes it to its
    experts as ``post_gemm2_hook`` once the weights are loaded, as vLLM's own
    Muse Spark Open MoE methods do.
    """

    muse_post_expert_finalize: Callable[[UnfinalizedMoEOutput, torch.Tensor], None]

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        finalize = getattr(self, "muse_post_expert_finalize", None)
        if finalize is None:
            raise RuntimeError(
                f"MoE layer '{self.layer_name}' has no post-expert finalize; "
                "MuseSparkRoutedExperts must be driven by MuseMoERunner"
            )
        self.post_gemm2_hook = finalize


def _validate_deployment(moe_config: FusedMoEConfig) -> None:
    """Reject deployments the post-expert finalize cannot run on.

    The finalize all-reduces GEMM2 rows across tensor-parallel ranks, so every
    rank must hold the same tokens.
    """
    _muse_moe_runner.validate_deployment(moe_config, kernel_routes=False)
    parallel_config = moe_config.moe_parallel_config
    if parallel_config.dp_size != 1 or parallel_config.pcp_size != 1:
        raise NotImplementedError(
            "QuantSuite MoE on MuseSparkRoutedExperts requires data-parallel "
            "and prefill-context-parallel sizes of 1"
        )


class _MuseSparkOpenRoutedExperts(_muse_moe_runner.MuseSparkRoutedExperts):
    def _get_quant_method(
        self,
        prefix: str,
        quant_config: QuantizationConfig | None,
        moe_config: FusedMoEConfig,
    ) -> FusedMoEMethodBase:
        if isinstance(
            quant_config, QuantSuiteConfig
        ) and quant_config.quant_recipe.has_moe_recipes(prefix):
            _validate_deployment(moe_config)
            return _PostExpertFinalizeMoEMethod(
                quant_config.quant_recipe,
                prefix,
                moe_config=moe_config,
            )
        return super()._get_quant_method(prefix, quant_config, moe_config)


class _MuseSparkOpen1xMoE(_model.MuseSpark1xMoE):
    post_norm_routed_experts_cls = _MuseSparkOpenRoutedExperts


class _MuseSparkOpen1xDecoderLayer(_model.MuseSpark1xDecoderLayer):
    moe_cls = _MuseSparkOpen1xMoE


_UpstreamMuseSpark = _multimodal.MuseSparkForConditionalGeneration


class MuseSparkForConditionalGeneration(_UpstreamMuseSpark):
    decoder_layer_cls = _MuseSparkOpen1xDecoderLayer
    supported_quantization_configs: tuple[type[QuantizationConfig], ...] = (
        *_UpstreamMuseSpark.supported_quantization_configs,
        QuantSuiteConfig,
    )
    supported_quantization_description = (
        f"{_UpstreamMuseSpark.supported_quantization_description} or QuantSuite "
        "(quant_suite)"
    )
