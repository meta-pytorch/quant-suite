# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Spark Open adapter tests, run against stand-ins for vLLM's model."""

from __future__ import annotations

import importlib
import sys
import unittest
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import quant_suite_vllm.plugin as plugin
import torch
from quant_suite_recipe.definition import QuantMoERecipe, QuantRecipe
from quant_suite_vllm.moe.method import QuantSuiteMoEMethod
from quant_suite_vllm.quant_config import QuantSuiteConfig


_ADAPTER_MODULE = "quant_suite_vllm.models.muse_spark_open"
_NVIDIA_PACKAGE = "vllm.models.muse_spark.nvidia"
_EXPERTS = "model.layers.1.feed_forward.experts"


class _OtherConfig:
    pass


class _RoutedExperts:
    def _get_quant_method(
        self, prefix: str, quant_config: object, moe_config: object
    ) -> tuple[str, str]:
        return ("vllm", prefix)


class _MoE:
    post_norm_routed_experts_cls: type[_RoutedExperts] = _RoutedExperts


class _DecoderLayer:
    moe_cls: type[_MoE] = _MoE


class _MuseSpark:
    decoder_layer_cls: type[_DecoderLayer] = _DecoderLayer
    supported_quantization_configs: tuple[type[object], ...] = (_OtherConfig,)
    supported_quantization_description = "other"


def _module(name: str, **attributes: object) -> ModuleType:
    module = ModuleType(name)
    module.__dict__.update(attributes)
    return module


def _import_adapter(validate_deployment: Mock) -> Any:
    nvidia = _module(
        _NVIDIA_PACKAGE,
        model=_module(
            f"{_NVIDIA_PACKAGE}.model",
            MuseSpark1xMoE=_MoE,
            MuseSpark1xDecoderLayer=_DecoderLayer,
        ),
        multimodal=_module(
            f"{_NVIDIA_PACKAGE}.multimodal",
            MuseSparkForConditionalGeneration=_MuseSpark,
        ),
        muse_moe_runner=_module(
            f"{_NVIDIA_PACKAGE}.muse_moe_runner",
            MuseSparkRoutedExperts=_RoutedExperts,
            validate_deployment=validate_deployment,
        ),
    )
    with patch.dict(sys.modules, {_NVIDIA_PACKAGE: nvidia}):
        sys.modules.pop(_ADAPTER_MODULE, None)
        try:
            return importlib.import_module(_ADAPTER_MODULE)
        finally:
            sys.modules.pop(_ADAPTER_MODULE, None)


class MuseSparkOpenAdapterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.validate_deployment = Mock()
        self.adapter = _import_adapter(self.validate_deployment)
        self.quant_config = QuantSuiteConfig(
            QuantRecipe(moe_recipe={_EXPERTS: QuantMoERecipe()})
        )
        moe_cls = (
            self.adapter.MuseSparkForConditionalGeneration.decoder_layer_cls.moe_cls
        )
        self.experts = moe_cls.post_norm_routed_experts_cls()
        self.moe_config: Any = SimpleNamespace(
            has_bias=False,
            is_act_and_mul=True,
            moe_parallel_config=SimpleNamespace(dp_size=1, pcp_size=1),
        )

    def test_model_accepts_quant_suite_config_and_vllm_configs(self) -> None:
        model_cls = self.adapter.MuseSparkForConditionalGeneration

        self.assertTrue(issubclass(model_cls, _MuseSpark))
        self.assertEqual(
            model_cls.supported_quantization_configs, (_OtherConfig, QuantSuiteConfig)
        )
        self.assertEqual(_MuseSpark.supported_quantization_configs, (_OtherConfig,))
        self.assertIn("quant_suite", model_cls.supported_quantization_description)

    def test_model_builds_layers_from_vllm_classes(self) -> None:
        layer_cls = self.adapter.MuseSparkForConditionalGeneration.decoder_layer_cls

        self.assertTrue(issubclass(layer_cls, _DecoderLayer))
        self.assertTrue(issubclass(layer_cls.moe_cls, _MoE))
        self.assertTrue(
            issubclass(layer_cls.moe_cls.post_norm_routed_experts_cls, _RoutedExperts)
        )

    def test_matched_experts_get_the_quant_suite_moe_method(self) -> None:
        method = self.experts._get_quant_method(
            _EXPERTS, self.quant_config, self.moe_config
        )

        self.assertIsInstance(method, QuantSuiteMoEMethod)
        self.assertEqual(method.layer_name, _EXPERTS)
        self.assertIsNone(method.post_gemm2_hook)
        self.validate_deployment.assert_called_once_with(
            self.moe_config, kernel_routes=False
        )

    def test_matched_experts_reject_data_parallel_deployments(self) -> None:
        for name, sizes in (
            ("data parallel", {"dp_size": 2, "pcp_size": 1}),
            ("prefill context parallel", {"dp_size": 1, "pcp_size": 2}),
        ):
            with self.subTest(name=name):
                self.moe_config.moe_parallel_config = SimpleNamespace(**sizes)
                with self.assertRaisesRegex(NotImplementedError, "sizes of 1"):
                    self.experts._get_quant_method(
                        _EXPERTS, self.quant_config, self.moe_config
                    )

    def test_other_experts_keep_the_vllm_method(self) -> None:
        cases = (
            (
                "unmatched layer",
                "model.layers.0.feed_forward.experts",
                self.quant_config,
            ),
            ("other quantization", _EXPERTS, _OtherConfig()),
            ("no quantization", _EXPERTS, None),
        )
        for name, prefix, quant_config in cases:
            with self.subTest(name=name):
                self.assertEqual(
                    self.experts._get_quant_method(
                        prefix, quant_config, self.moe_config
                    ),
                    ("vllm", prefix),
                )
        self.validate_deployment.assert_not_called()

    def test_loaded_method_hands_gemm2_rows_to_the_post_expert_finalize(
        self,
    ) -> None:
        method = self.experts._get_quant_method(
            _EXPERTS, self.quant_config, self.moe_config
        )
        finalize = Mock()
        method.muse_post_expert_finalize = finalize

        with patch.object(QuantSuiteMoEMethod, "process_weights_after_loading"):
            method.process_weights_after_loading(torch.nn.Module())

        self.assertIs(method.post_gemm2_hook, finalize)

    def test_loading_without_a_post_expert_finalize_raises(self) -> None:
        method = self.experts._get_quant_method(
            _EXPERTS, self.quant_config, self.moe_config
        )

        with (
            patch.object(QuantSuiteMoEMethod, "process_weights_after_loading"),
            self.assertRaisesRegex(RuntimeError, "no post-expert finalize"),
        ):
            method.process_weights_after_loading(torch.nn.Module())


class MuseSparkOpenRegistrationTest(unittest.TestCase):
    def _register(self, entries: dict[str, object], *, is_cuda: bool = True) -> Mock:
        registry = Mock(models=entries)
        modules = {
            "vllm.model_executor.models": SimpleNamespace(ModelRegistry=registry),
            "vllm.platforms": SimpleNamespace(
                current_platform=Mock(is_cuda=Mock(return_value=is_cuda))
            ),
        }
        with patch.object(plugin, "import_module", side_effect=modules.__getitem__):
            plugin._register_muse_spark_open_model()
        return registry

    def test_points_the_architecture_at_the_adapter(self) -> None:
        registry = self._register(
            {
                "MuseSparkForConditionalGeneration": SimpleNamespace(
                    module_name="vllm.models.muse_spark"
                )
            }
        )

        registry.register_model.assert_called_once_with(
            "MuseSparkForConditionalGeneration",
            "quant_suite_vllm.models.muse_spark_open:MuseSparkForConditionalGeneration",
        )

    def test_leaves_missing_or_replaced_entries_and_other_platforms(self) -> None:
        upstream: dict[str, object] = {
            "MuseSparkForConditionalGeneration": SimpleNamespace(
                module_name="vllm.models.muse_spark"
            )
        }
        cases: tuple[tuple[str, dict[str, object], bool], ...] = (
            ("missing", {}, True),
            (
                "replaced",
                {
                    "MuseSparkForConditionalGeneration": SimpleNamespace(
                        module_name="other_plugin.muse_spark"
                    )
                },
                True,
            ),
            ("not CUDA", upstream, False),
        )
        for name, entries, is_cuda in cases:
            with self.subTest(name=name):
                registry = self._register(entries, is_cuda=is_cuda)
                registry.register_model.assert_not_called()
