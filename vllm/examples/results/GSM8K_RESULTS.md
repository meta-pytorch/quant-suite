# QuantSuite vLLM GSM8K results

The primary matrix measures the test split of OpenAI's
[Grade School Math (GSM8K)](https://github.com/openai/grade-school-math),
released under the MIT license. Values are percentages reported as
`mean ± sample standard error`. The evaluated low-bit formats follow
[*Unveiling the Potential of Quantization with MXFP4: Strategies for
Quantization Error Reduction*](https://arxiv.org/abs/2603.08713).

All tables were measured with vLLM 0.33.0, lm-evaluation-harness 0.4.13,
PyTorch 2.14.0+cu132, and Transformers 5.20.2 on one NVIDIA B200, with
QuantSuite at commit `08ce6ad`.

## Configurations and presets

A configuration name ends with its scope. `core` quantizes every Linear
activation and weight in Llama and Qwen, and the routed-MoE `a1`, `w13`, `a2`,
and `w2` in OLMoE, DeepSeek, and Kimi. Every other scope includes `core`:
`kv_all` adds Attention K and V in every softmax-Attention layer, `qkvp_first`
adds Q, K, V, and P in the first softmax-Attention layer, `qkvp_all` adds Q, K,
V, and P in every softmax-Attention layer, and `kda_state_all` adds the
recurrent state of every KDA layer. Attention and KDA tensors use the
configuration's core preset. `bf16` and `bf16_custom_noop` quantize nothing.

The Core preset columns below name the fake-quantization format of each
configuration. The presets are entries of `FAKE_PRESETS` in
[`core/quant_suite_core/fake_presets.py`](../../../core/quant_suite_core/fake_presets.py),
except `mxfp4_plus2`, which the experimental
[`mx_plus`](../../../experimental/mx_plus/) package defines. Two Llama/Qwen
configurations write an inline config instead of a preset; they are listed by
recipe.

| Preset | Element | Block | Scale dtype | Scale normalization | Scale rounding | Second-level scale | Element rounding | Hadamard | Extension |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mxfp8` | E4M3 | 1x16 | E8M0 | `pow2max` | OAS_S | none | nearest | none | none |
| `mxfp6` | E2M3 | 1x16 | E8M0 | `pow2max` | OAS | none | nearest | none | none |
| `mxfp4` | E2M1 | 1x16 | E8M0 | `pow2max` | OAS | none | nearest | none | none |
| `mxfp4_ocp` | E2M1 | 1x32 | E8M0 | `pow2max` | floor | none | nearest | none | none |
| inline, `mxfp4_16_floor_core` | E2M1 | 1x16 | E8M0 | `pow2max` | floor | none | nearest | none | none |
| `mxfp4_mbs128` | E2M1 | 1x16 | E8M0 | `pow2max` | OAS | MBS128, E0M8, static | nearest | none | none |
| inline, `mxfp4_mbs128_wdyn_core` weight | E2M1 | 1x16 | E8M0 | `pow2max` | OAS | MBS128, E0M8, dynamic | nearest | none | none |
| `nvfp4` | E2M1 | 1x16 | FP8 (E4M3) | `amax` | none | tensorwise, FP32 | nearest | none | none |
| `mxfp4_plus2` | E2M1 | 1x32 | E8M0 | `pow2max` | floor | none | nearest | none | MX+, 2 extra mantissa bits |

- Every preset is symmetric. `mxfp4_mbs128_wdyn_core` uses `mxfp4_mbs128` for
  activations and the inline dynamic config for weights.
- Scale normalization: `pow2max` divides the block amax by the largest power of
  two in the element range; `amax` divides it by the element format's largest
  value.
- Scale rounding: floor rounds the E8M0 block scale down to a power of two. OAS
  (overflow-aware scaling) rounds down unless the block amax would then round
  past the element format's largest value, in which case it rounds up. OAS_S
  is OAS for element formats that reserve the all-ones code, such as E4M3, so
  the largest value is skipped. For `nvfp4`, the FP8 block scale is a plain
  round-to-nearest cast.
- Second-level scale: MBS128 is a macro block scale shared by the quant blocks
  in each run of 128 elements along a row. Its E0M8 factor lies in `[1, 2)`.
  Static derives it from the macro block's amax; dynamic picks the candidate
  with the smallest squared reconstruction error over the macro block.
  `nvfp4` instead has one FP32 scale per tensor.
- Element rounding: nearest rounds to nearest, ties to even. No configuration
  uses stochastic rounding (SR), and no recipe applies a Hadamard transform.
- Extension: MX+ gives each block's largest element two extra mantissa bits.

## Unified Llama/Qwen protocol

The Llama and Qwen tables use the `gsm8k_llama` version 3 task with fixed
8-shot CoT through local chat completions. The full protocol and the commands
are in
[`GSM8K_REPRODUCTION.md`](../GSM8K_REPRODUCTION.md#2-unified-protocol). Flash
and Custom rows differ only in client concurrency and request timeout, which do
not alter the task, prompt construction, chat rendering, generation, or
scoring.

Strict and flexible are the task's independent `strict-match` and
`flexible-extract` filters; flexible extraction is not mathematically required
to be higher.

Q, K, and V name the corresponding Attention tensors. P is `attn_weights`, the
post-softmax weights before multiplication by V. All Linear biases are
unquantized, and omitted recipe fields remain unquantized.

## Llama 3.1 8B Instruct

- Model: `meta-llama/Llama-3.1-8B-Instruct`
- Revision: `0e9e39f249a16976918f6564b8830bc894c89659`
- Compatible Attention layers: 0–31

| Configuration | Core preset | Attention | Backend | Strict match | Flexible extract |
| --- | --- | --- | --- | ---: | ---: |
| `bf16` | native BF16 | native | Flash | 85.140258 ± 0.979750 | 85.898408 ± 0.958670 |
| `bf16_custom_noop` | BF16 | explicit Q/K/V/P none | Custom GQA | 85.670963 ± 0.965090 | 86.050038 ± 0.954343 |
| `mxfp8_core` | `mxfp8` | none | Flash | 85.291888 ± 0.975606 | 85.443518 ± 0.971427 |
| `mxfp8_qkvp_all` | `mxfp8` | `mxfp8` Q/K/V/P, 32 layers | Custom GQA | 83.851403 ± 1.013596 | 84.230478 ± 1.003890 |
| `mxfp6_core` | `mxfp6` | none | Flash | 85.064443 ± 0.981809 | 85.670963 ± 0.965090 |
| `mxfp6_qkvp_all` | `mxfp6` | `mxfp6` Q/K/V/P, 32 layers | Custom GQA | 84.609553 ± 0.993980 | 84.988628 ± 0.983859 |
| `mxfp4_ocp_core` | `mxfp4_ocp` | none | Flash | 58.150114 ± 1.358829 | 58.529189 ± 1.357062 |
| `mxfp4_16_floor_core` | inline, 1x16 floor | none | Flash | 57.467779 ± 1.361801 | 57.998484 ± 1.359512 |
| `mxfp4_core` | `mxfp4` | none | Flash | 71.872631 ± 1.238479 | 72.858226 ± 1.224900 |
| `mxfp4_kv_all` | `mxfp4` | `mxfp4` K/V, 32 layers | Custom GQA | 56.557998 ± 1.365351 | 57.012889 ± 1.363634 |
| `mxfp4_qkvp_first` | `mxfp4` | `mxfp4` Q/K/V/P, layer 0 | Custom GQA | 71.038666 ± 1.249393 | 71.796816 ± 1.239493 |
| `mxfp4_qkvp_all` | `mxfp4` | `mxfp4` Q/K/V/P, 32 layers | Custom GQA | 28.506444 ± 1.243504 | 29.037149 ± 1.250359 |
| `mxfp4_mbs128_core` | `mxfp4_mbs128` | none | Flash | 76.876422 ± 1.161359 | 78.241092 ± 1.136523 |
| `mxfp4_mbs128_wdyn_core` | `mxfp4_mbs128`, dynamic weight | none | Flash | 79.833207 ± 1.105230 | 80.136467 ± 1.098969 |
| `nvfp4_core` | `nvfp4` | none | Flash | 77.937832 ± 1.142196 | 79.150872 ± 1.118959 |
| `nvfp4_qkvp_all` | `nvfp4` | `nvfp4` Q/K/V/P, 32 layers | Custom GQA | 65.807430 ± 1.306609 | 68.385140 ± 1.280763 |

## Qwen3-8B

- Model: `Qwen/Qwen3-8B`
- Revision: `2069b3fae1114555f3c020c81410e51fa0f656f2`
- Compatible Attention layers: 0–35
- Thinking: disabled

| Configuration | Core preset | Attention | Backend | Strict match | Flexible extract |
| --- | --- | --- | --- | ---: | ---: |
| `bf16` | native BF16 | native | Flash | 90.978014 ± 0.789154 | 90.902199 ± 0.792132 |
| `bf16_custom_noop` | BF16 | explicit Q/K/V/P none | Custom GQA | 91.281274 ± 0.777069 | 91.281274 ± 0.777069 |
| `mxfp8_core` | `mxfp8` | none | Flash | 91.660349 ± 0.761565 | 91.584534 ± 0.764702 |
| `mxfp8_qkvp_all` | `mxfp8` | `mxfp8` Q/K/V/P, 36 layers | Custom GQA | 91.432904 ± 0.770922 | 91.357089 ± 0.774004 |
| `mxfp6_core` | `mxfp6` | none | Flash | 90.674754 ± 0.800969 | 90.674754 ± 0.800969 |
| `mxfp6_qkvp_all` | `mxfp6` | `mxfp6` Q/K/V/P, 36 layers | Custom GQA | 91.281274 ± 0.777069 | 91.281274 ± 0.777069 |
| `mxfp4_ocp_core` | `mxfp4_ocp` | none | Flash | 70.659591 ± 1.254183 | 83.093252 ± 1.032417 |
| `mxfp4_16_floor_core` | inline, 1x16 floor | none | Flash | 73.009856 ± 1.222744 | 84.306293 ± 1.001925 |
| `mxfp4_core` | `mxfp4` | none | Flash | 86.808188 ± 0.932127 | 87.869598 ± 0.899289 |
| `mxfp4_kv_all` | `mxfp4` | `mxfp4` K/V, 36 layers | Custom GQA | 78.771797 ± 1.126378 | 82.486732 ± 1.046931 |
| `mxfp4_qkvp_first` | `mxfp4` | `mxfp4` Q/K/V/P, layer 0 | Custom GQA | 86.201668 ± 0.949978 | 89.234268 ± 0.853748 |
| `mxfp4_qkvp_all` | `mxfp4` | `mxfp4` Q/K/V/P, 36 layers | Custom GQA | 73.388931 ± 1.217275 | 75.360121 ± 1.186950 |
| `mxfp4_mbs128_core` | `mxfp4_mbs128` | none | Flash | 87.793783 ± 0.901705 | 88.021228 ± 0.894421 |
| `mxfp4_mbs128_wdyn_core` | `mxfp4_mbs128`, dynamic weight | none | Flash | 86.277483 ± 0.947781 | 87.717968 ± 0.904111 |
| `nvfp4_core` | `nvfp4` | none | Flash | 88.097043 ± 0.891970 | 88.400303 ± 0.882049 |
| `nvfp4_qkvp_all` | `nvfp4` | `nvfp4` Q/K/V/P, 36 layers | Custom GQA | 86.277483 ± 0.947781 | 86.277483 ± 0.947781 |

## Experimental MX+ rows

These rows use the experimental
[`mx_plus`](../../../experimental/mx_plus/) package and its `mxfp4_plus2`
preset: the `mxfp4_ocp` format (E2M1, 1x32 blocks, E8M0 `pow2max` scale, floor
rounding) with two extra mantissa bits on each block's largest element. They
are not part of the 16-configuration matrix above. They use the same unified
protocol, with `quant_suite_mx_plus` installed so the plugin selects the
`mx_plus` recipe runtime. The `bf16` and `mxfp4_ocp_core` rows are repeated
from the tables above for comparison; `mxfp4_ocp_core` differs from
`mxfp4_plus2_core` only by the MX+ extension. Steps to reproduce are in
[`GSM8K_REPRODUCTION.md`](../GSM8K_REPRODUCTION.md#6-experimental-mx-rows).

| Model | Configuration | Core preset | Attention | Backend | Strict match | Flexible extract |
| --- | --- | --- | --- | --- | ---: | ---: |
| Llama 3.1 8B Instruct | `bf16` | native BF16 | native | Flash | 85.140258 ± 0.979750 | 85.898408 ± 0.958670 |
| Llama 3.1 8B Instruct | `mxfp4_ocp_core` | `mxfp4_ocp` | none | Flash | 58.150114 ± 1.358829 | 58.529189 ± 1.357062 |
| Llama 3.1 8B Instruct | `mxfp4_plus2_core` | `mxfp4_plus2` | none | Flash | 61.865049 ± 1.337909 | 62.092494 ± 1.336363 |
| Qwen3-8B | `bf16` | native BF16 | native | Flash | 90.978014 ± 0.789154 | 90.902199 ± 0.792132 |
| Qwen3-8B | `mxfp4_ocp_core` | `mxfp4_ocp` | none | Flash | 70.659591 ± 1.254183 | 83.093252 ± 1.032417 |
| Qwen3-8B | `mxfp4_plus2_core` | `mxfp4_plus2` | none | Flash | 77.710387 ± 1.146392 | 86.201668 ± 0.949978 |

The recipes are `llama_3_1_8b_instruct/mxfp4_plus2_core.yaml` and
`qwen3_8b/mxfp4_plus2_core.yaml` in
[`experimental/mx_plus/examples/`](../../../experimental/mx_plus/examples/).
They apply MXFP4 + MX+ to every Linear activation and weight, the
configuration the MX+ paper reports; the same config can be used for any
tensor.

## Backend controls

The control comparison is native BF16 with `FLASH_ATTN` (`bf16`) versus BF16
on the `CUSTOM` GQA path with Q, K, V, and P explicitly set to `none`
(`bf16_custom_noop`). Paired differences are Custom minus Flash in percentage
points; the SE is from per-sample differences.

| Model | Metric | Paired difference ± SE | Custom-only / Flash-only | Exact McNemar p |
| --- | --- | ---: | ---: | ---: |
| Llama 3.1 8B Instruct | Strict | +0.530705 ± 0.562282 | 31 / 24 | 0.418754 |
| Llama 3.1 8B Instruct | Flexible | +0.151630 ± 0.525444 | 25 / 23 | 0.885433 |
| Qwen3-8B | Strict | +0.303260 ± 0.262598 | 8 / 4 | 0.387695 |
| Qwen3-8B | Flexible | +0.379075 ± 0.251329 | 8 / 3 | 0.226562 |

No backend-control shift is detectable at this sample size.

For scale, a second `bf16` run with identical settings differs from the first
by +0.151630 (Llama) and -0.075815 (Qwen) flexible-extract points; 16 and 9 of
the 1,319 questions change flexible-extract correctness between the two runs.

## Paper references

The Paper format column uses the paper's names; Configuration is the
corresponding row above (`mxfp4_plus2_core` is in the
[MX+ rows](#experimental-mx-rows)).

| Model | Paper format | Configuration | Paper GSM8K | Current strict | Current flexible |
| --- | --- | --- | ---: | ---: | ---: |
| Llama | BF16 | `bf16` | 83.18 | 85.140258 | 85.898408 |
| Llama | MXFP4-OCP | `mxfp4_ocp_core` | 65.37 | 58.150114 | 58.529189 |
| Llama | MX+ | `mxfp4_plus2_core` | 69.74 | 61.865049 | 62.092494 |
| Llama | MXFP4-16 | `mxfp4_16_floor_core` | 62.49 | 57.467779 | 57.998484 |
| Llama | MXFP4-16-OAS | `mxfp4_core` | 69.50 | 71.872631 | 72.858226 |
| Llama | MBS-S | `mxfp4_mbs128_core` | 74.37 | 76.876422 | 78.241092 |
| Llama | MBS-H | `mxfp4_mbs128_wdyn_core` | 78.52 | 79.833207 | 80.136467 |
| Llama | NVFP4 | `nvfp4_core` | 77.12 | 77.937832 | 79.150872 |
| Qwen | BF16 | `bf16` | 90.38 | 90.978014 | 90.902199 |
| Qwen | MXFP4-OCP | `mxfp4_ocp_core` | 83.83 | 70.659591 | 83.093252 |
| Qwen | MX+ | `mxfp4_plus2_core` | 86.29 | 77.710387 | 86.201668 |
| Qwen | MXFP4-16 | `mxfp4_16_floor_core` | 83.12 | 73.009856 | 84.306293 |
| Qwen | MXFP4-16-OAS | `mxfp4_core` | 87.52 | 86.808188 | 87.869598 |
| Qwen | MBS-S | `mxfp4_mbs128_core` | 87.84 | 87.793783 | 88.021228 |
| Qwen | MBS-H | `mxfp4_mbs128_wdyn_core` | 87.92 | 86.277483 | 87.717968 |
| Qwen | NVFP4 | `nvfp4_core` | 88.78 | 88.097043 | 88.400303 |

These columns compare paper values with results from the unified protocol; they
are not exact-reproduction claims. The Llama rows use a different evaluation
protocol from the paper's Llama values, so absolute values differ. The paper's
comparison of MXFP4-OCP, MBS-S, MBS-H, and NVFP4 holds: MXFP4-OCP is less
accurate than the other three in both columns, and MBS-S and MBS-H are within
1.5 points of NVFP4 in flexible-extract accuracy (within 2.75 points in the
paper's values). The official
[Llama 3.1 8B Instruct model
card](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) reports 84.5 for
GSM8K 8-shot CoT.

## Model-specific protocols

OLMoE, DeepSeek, and Kimi use their model-appropriate protocols, described in
[`GSM8K_REPRODUCTION.md`](../GSM8K_REPRODUCTION.md#model-specific-protocols).
They are not part of the unified 32-row Llama/Qwen matrix.

## OLMoE 1B-7B Instruct

- Model: `allenai/OLMoE-1B-7B-0924-Instruct`
- Revision: `7f1c97f440f06ce36705e4f2b843edb5925f4498`
- Protocol: chat completions with the checkpoint chat template
- Server: MHA, context 4096, GPU memory utilization 0.50
- Backend: `CUSTOM` for QuantSuite rows, `FLASH_ATTN` for `bf16`
- Core: routed-MoE `a1`, `w13`, `a2`, and `w2`
- Compatible Attention layers: all 16 MHA layers

| Configuration | Core preset | Attention quantization | Strict match | Flexible extract |
| --- | --- | --- | ---: | ---: |
| `bf16` | native BF16 | none | 46.778 ± 1.374 | 46.247 ± 1.373 |
| `mxfp8_core` | `mxfp8` | none | 47.233 ± 1.375 | 46.096 ± 1.373 |
| `mxfp8_qkvp_all` | `mxfp8` | `mxfp8` Q/K/V/P, 16 layers | 45.337 ± 1.371 | 44.807 ± 1.370 |
| `mxfp6_core` | `mxfp6` | none | 46.475 ± 1.374 | 45.868 ± 1.373 |
| `mxfp6_qkvp_all` | `mxfp6` | `mxfp6` Q/K/V/P, 16 layers | 46.020 ± 1.373 | 45.262 ± 1.371 |
| `mxfp4_core` | `mxfp4` | none | 41.243 ± 1.356 | 41.243 ± 1.356 |
| `mxfp4_kv_all` | `mxfp4` | `mxfp4` K/V, 16 layers | 28.203 ± 1.239 | 28.279 ± 1.241 |
| `mxfp4_qkvp_first` | `mxfp4` | `mxfp4` Q/K/V/P, layer 0 | 35.178 ± 1.315 | 35.330 ± 1.317 |
| `mxfp4_qkvp_all` | `mxfp4` | `mxfp4` Q/K/V/P, 16 layers | 25.701 ± 1.204 | 26.232 ± 1.212 |
| `nvfp4_core` | `nvfp4` | none | 44.276 ± 1.368 | 44.049 ± 1.367 |
| `nvfp4_qkvp_all` | `nvfp4` | `nvfp4` Q/K/V/P, 16 layers | 40.106 ± 1.350 | 39.121 ± 1.344 |

## DeepSeek V2 Lite Chat

- Model: `deepseek-ai/DeepSeek-V2-Lite-Chat`
- Revision: `85864749cd611b4353ce1decdb286193298f64c7`
- Protocol: the published fixed eight-shot chain-of-thought content in one
  checkpoint-templated user message, sent to the completions endpoint
- Server: MLA, context 8192, GPU memory utilization 0.50
- Backend: `CUSTOM_MLA` for QuantSuite rows, vLLM `CUTLASS_MLA` for `bf16`
- Core: routed-MoE `a1`, `w13`, `a2`, and `w2`
- Compatible Attention layers: all 27 MLA layers
- Output allowance: 2,048 tokens

The published prompt elicits answers in `The answer is ...` form. Flexible
numeric exact match is therefore the primary metric. Strict match is marked
N/A because lm-eval's strict GSM8K extractor requires a `####` answer marker
that this protocol does not request.

| Configuration | Core preset | Attention quantization | Strict match | Flexible extract | Responses truncated at 2,048 tokens |
| --- | --- | --- | ---: | ---: | ---: |
| `bf16` | native BF16 | none | N/A | 71.039 ± 1.249 | 0 |
| `mxfp8_core` | `mxfp8` | none | N/A | 70.887 ± 1.251 | 2 |
| `mxfp8_qkvp_all` | `mxfp8` | `mxfp8` Q/K/V/P, 27 layers | N/A | 71.039 ± 1.249 | 2 |
| `mxfp6_core` | `mxfp6` | none | N/A | 71.266 ± 1.246 | 0 |
| `mxfp6_qkvp_all` | `mxfp6` | `mxfp6` Q/K/V/P, 27 layers | N/A | 69.598 ± 1.267 | 3 |
| `mxfp4_core` | `mxfp4` | none | N/A | 67.930 ± 1.285 | 1 |
| `mxfp4_kv_all` | `mxfp4` | `mxfp4` K/V, 27 layers | N/A | 26.535 ± 1.216 | 12 |
| `mxfp4_qkvp_first` | `mxfp4` | `mxfp4` Q/K/V/P, layer 0 | N/A | 68.461 ± 1.279 | 1 |
| `mxfp4_qkvp_all` | `mxfp4` | `mxfp4` Q/K/V/P, 27 layers | N/A | 11.448 ± 0.877 | 45 |
| `nvfp4_core` | `nvfp4` | none | N/A | 70.584 ± 1.255 | 1 |
| `nvfp4_qkvp_all` | `nvfp4` | `nvfp4` Q/K/V/P, 27 layers | N/A | 26.384 ± 1.213 | 24 |

The low MXFP4 Attention scores are not core-only evaluations. Each value in the `Responses truncated at
2,048 tokens` column is the number of the 1,319 responses that hit the output
limit and were truncated; those partial responses were still scored.

## Kimi-Linear 48B-A3B Base

- Model: `moonshotai/Kimi-Linear-48B-A3B-Base`
- Revision: `3b171c17bfc4ee348599b6781a2ca8715c21c8dc`
- Protocol: plain completions with the tokenizer from the same pinned checkpoint
- Server: KDA plus full-attention MLA, context 8192, GPU memory utilization 0.85
- Backend: `CUSTOM_MLA` for QuantSuite rows; for `bf16`, vLLM `CUTLASS_MLA`
  with the `flashinfer_cutlass` MoE backend
- Core: routed-MoE `a1`, `w13`, `a2`, and `w2`
- Compatible softmax-Attention layers: 3, 7, 11, 15, 19, 23, and 26
- KDA layers: 0–2, 4–6, 8–10, 12–14, 16–18, 20–22, 24, and 25

Kimi is a base checkpoint. The completions protocol sends prompts without a
chat template. All twelve Kimi rows use this protocol.

| Configuration | Core preset | Attention or KDA quantization | Strict match | Flexible extract |
| --- | --- | --- | ---: | ---: |
| `bf16` | native BF16 | none | 83.397 ± 1.025 | 83.321 ± 1.027 |
| `mxfp8_core` | `mxfp8` | none | 83.548 ± 1.021 | 83.472 ± 1.023 |
| `mxfp8_qkvp_all` | `mxfp8` | `mxfp8` Q/K/V/P, 7 MLA layers | 83.851 ± 1.014 | 83.776 ± 1.016 |
| `mxfp6_core` | `mxfp6` | none | 83.397 ± 1.025 | 83.321 ± 1.027 |
| `mxfp6_qkvp_all` | `mxfp6` | `mxfp6` Q/K/V/P, 7 MLA layers | 83.245 ± 1.029 | 83.169 ± 1.031 |
| `mxfp4_core` | `mxfp4` | none | 82.259 ± 1.052 | 82.183 ± 1.054 |
| `mxfp4_kv_all` | `mxfp4` | `mxfp4` K/V, 7 MLA layers | 80.364 ± 1.094 | 80.288 ± 1.096 |
| `mxfp4_qkvp_first` | `mxfp4` | `mxfp4` Q/K/V/P, MLA layer 3 | 82.108 ± 1.056 | 82.183 ± 1.054 |
| `mxfp4_qkvp_all` | `mxfp4` | `mxfp4` Q/K/V/P, 7 MLA layers | 80.743 ± 1.086 | 80.819 ± 1.085 |
| `mxfp4_kda_state_all` | `mxfp4` | `mxfp4` recurrent state, 20 KDA layers | 79.909 ± 1.104 | 79.985 ± 1.102 |
| `nvfp4_core` | `nvfp4` | none | 81.880 ± 1.061 | 81.804 ± 1.063 |
| `nvfp4_qkvp_all` | `nvfp4` | `nvfp4` Q/K/V/P, 7 MLA layers | 81.350 ± 1.073 | 81.425 ± 1.071 |

## Scientific scope

These scores use fake quantization. Llama and Qwen share the unified protocol;
OLMoE, DeepSeek, and Kimi use their model-appropriate protocols. Cross-protocol
and cross-model comparisons should therefore be interpreted cautiously.
