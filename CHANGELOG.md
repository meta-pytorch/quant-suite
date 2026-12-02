# Changelog

All notable changes to QuantSuite are documented in this file. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
project follows [Semantic Versioning](https://semver.org/). The API may
change before 1.0.

## [Unreleased]

### Added

- `QuantSuiteMoEMethod.post_gemm2_hook`: a layer that finalizes its experts'
  output itself sets this hook, with the contract of vLLM's
  `FusedMoEExperts.post_gemm2_hook`, and receives the unweighted, route-major
  GEMM2 rows as an `UnfinalizedMoEOutput` in place of the weighted top-k sum.
  `apply_quantized_fused_experts()` takes the same `post_gemm2_hook` argument.
- `quant_suite_vllm` lets vLLM's NVIDIA Muse Spark Open model
  (`MuseSparkForConditionalGeneration`) accept the `quant_suite` quantization
  method through `quant_suite_vllm.models.muse_spark_open`. Its expert layers
  that match a `moe_recipe` pattern run the QuantSuite MoE method with the
  model's post-expert finalize; the others keep vLLM's method.

### Changed

- `quant_suite_vllm` targets `vllm>=0.33,<0.34`.
- `quant_suite_vllm` gives a Linear, MoE, attention or KDA layer a QuantSuite
  method only when its module name matches a pattern in the recipe section for
  its kind. A layer that matches no pattern keeps vLLM's own implementation:
  `UnquantizedLinearMethod` for Linear layers and vLLM's default for MoE,
  attention and KDA layers. Under the `CUSTOM` attention backend, such an
  attention layer computes unquantized attention.
- `QuantRecipe.has_linear_recipes()`, `has_moe_recipes()` and
  `has_attention_recipes()` take an optional layer name and then report whether
  a pattern matches it, under the matching rule of the `get_*_recipe()`
  methods.
- The vLLM example results are measured with vLLM 0.33.0. The DeepSeek and
  Kimi `bf16` rows use vLLM's `CUTLASS_MLA` attention backend.

## 0.1.0

Initial public release.

- `quant_suite_core`: tensor-level building blocks: fake QDQ for MX, NVFP4 and
  related formats, native packed MXFP4/MXFP8/NVFP4, Hadamard and Triton
  utilities.
- `quant_suite_recipe`: typed, serializable recipes for tensors, transform
  pipelines, Linear, MoE and attention modules, and the runtime that executes
  them.
- `quant_suite_vllm`: vLLM integration: the `quant_suite` quantization method,
  MHA and MLA attention backends, and KDA recurrent-state quantization.
- `quant_suite_mx_plus` (experimental): MX+ extension and the template for
  experimental packages. Experimental packages have no stability guarantee.
