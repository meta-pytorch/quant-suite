# QuantSuite vLLM 0.33 limit-100 validation

These measurements validate integration behavior; they are not full-benchmark
quality claims. Each row uses 100 GSM8K examples and 100 examples from the
MMLU-Pro biology subset. Values are `metric ± standard error`.

## Common configuration

- vLLM 0.33.0, lm-evaluation-harness 0.4.13, PyTorch 2.14.0+cu132, and
  Transformers 5.20.2
- QuantSuite packages installed editable from commit `08ce6ad`
- BF16 checkpoint weights on one NVIDIA B200
- vLLM eager execution and tensor parallelism 1
- `local-chat-completions` with the checkpoint chat template
- Five-shot task defaults and deterministic greedy generation
- Server/request seed `1234`
- Harness seeds `0,1234,1234,1234`
- `--limit 100` for both `gsm8k` and `mmlu_pro_biology`

| Model | Hugging Face revision | Coverage | Backend | Context |
| --- | --- | --- | --- | ---: |
| `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a16976918f6564b8830bc894c89659` | Linear, GQA | `CUSTOM` | 4096 |
| `allenai/OLMoE-1B-7B-0924-Instruct` | `7f1c97f440f06ce36705e4f2b843edb5925f4498` | Linear, routed MoE, MHA | `CUSTOM` | 4096 |
| `deepseek-ai/DeepSeek-V2-Lite-Chat` | `85864749cd611b4353ce1decdb286193298f64c7` | Linear, routed MoE, MLA | `CUSTOM_MLA` through vLLM `CUSTOM` | 8192 |
| `moonshotai/Kimi-Linear-48B-A3B-Base` | `3b171c17bfc4ee348599b6781a2ca8715c21c8dc` | Linear, routed MoE, KDA, full-attention MLA | `CUSTOM_MLA` through vLLM `CUSTOM` | 8192 |

Every row uses the listed Hugging Face revision and the same QuantSuite
commit. With 100 examples per task, these measurements are integration
evidence rather than a controlled cross-preset accuracy comparison.

## Llama 3.1 8B Instruct

| Preset | Smoke | GSM8K strict | GSM8K flexible | MMLU-Pro biology | Evaluation time |
| --- | --- | ---: | ---: | ---: | ---: |
| `no_quant` | `OK` | 0.80 ± 0.0402 | 0.81 ± 0.0394 | 0.63 ± 0.0485 | 461.76 s |
| `fake_mxfp8` | `OK` | 0.83 ± 0.0378 | 0.83 ± 0.0378 | 0.65 ± 0.0479 | 587.44 s |
| `fake_mxfp6` | `OK` | 0.81 ± 0.0394 | 0.81 ± 0.0394 | 0.57 ± 0.0498 | 551.57 s |
| `fake_mxfp4` | `OK` | 0.29 ± 0.0456 | 0.36 ± 0.0482 | 0.24 ± 0.0429 | 1,241.79 s |

## OLMoE 1B-7B Instruct

| Preset | Smoke | GSM8K strict | GSM8K flexible | MMLU-Pro biology | Startup | Evaluation time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `no_quant` | `OK.` | 0.5000 ± 0.0503 | 0.5000 ± 0.0503 | 0.2000 ± 0.0402 | 35 s | 253.96 s |
| `fake_mxfp8` | `OK. How can I assist you today` | 0.5000 ± 0.0503 | 0.4900 ± 0.0502 | 0.3000 ± 0.0461 | 40 s | 343.60 s |
| `fake_mxfp6` | `OK.` | 0.4500 ± 0.0500 | 0.4400 ± 0.0499 | 0.2600 ± 0.0441 | 35 s | 345.76 s |
| `fake_mxfp4` | `OK, I understand. How can I` | 0.1800 ± 0.0386 | 0.1700 ± 0.0378 | 0.1900 ± 0.0394 | 40 s | 457.73 s |

## DeepSeek V2 Lite Chat

| Preset | Smoke | GSM8K strict | GSM8K flexible | MMLU-Pro biology | Startup | Evaluation time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `no_quant` | `OK` | 0.01 ± 0.0100 | 0.47 ± 0.0502 | 0.23 ± 0.0423 | 45 s | 436.43 s |
| `fake_mxfp8` | `OK` | 0.02 ± 0.0141 | 0.47 ± 0.0502 | 0.27 ± 0.0446 | 45 s | 629.25 s |
| `fake_mxfp6` | `OK` | 0.01 ± 0.0100 | 0.40 ± 0.0492 | 0.17 ± 0.0378 | 45 s | 738.60 s |
| `fake_mxfp4` | `OK` | 0.00 ± 0.0000 | 0.03 ± 0.0171 | 0.00 ± 0.0000 | 45 s | 1,582.86 s |

DeepSeek uses an 8192-token context: an MMLU-Pro request can have at least
2,049 input tokens and request 2,048 output tokens, which exceeds 4096.

## Kimi Linear 48B A3B Base

The fake KDA recipes quantize Linear and MoE tensors with the selected preset.
Within Attention, they quantize only `recurrent_state`; Q, K, V, and attention
weights remain no-ops.

| Preset | Smoke | GSM8K strict | GSM8K flexible | MMLU-Pro biology | Startup | Evaluation time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `no_quant` | `nOK:OK:OK:OK` | 0.8200 ± 0.0386 | 0.8200 ± 0.0386 | 0.6700 ± 0.0473 | 50 s | 917.63 s |
| `kda_fake_mxfp8` | `Reply with exactly: OK: 1` | 0.8000 ± 0.0402 | 0.7700 ± 0.0423 | 0.6200 ± 0.0488 | 50 s | 911.22 s |
| `kda_fake_mxfp6` | `Reply with exactly: OK: 1` | 0.8000 ± 0.0402 | 0.7900 ± 0.0409 | 0.5800 ± 0.0496 | 50 s | 754.40 s |
| `kda_fake_mxfp4` | `Reply with exactly: OK}Reply with` | 0.7100 ± 0.0456 | 0.6900 ± 0.0465 | 0.5400 ± 0.0501 | 50 s | 1,114.17 s |

Kimi runs at tensor parallelism 1; the checkpoint is approximately 92 GiB and
fits on one B200.

## Setup

lm-eval's API models need `lm-eval[api]==0.4.13`, which supplies `tenacity`,
`openai`, and `tiktoken`. The provided setup scripts install this extra.

## Interpretation

The smoke responses demonstrate a healthy generation path, not exact
instruction following; some models continued after the requested `OK`. The
scores cover only 100 examples per task and one MMLU-Pro subject, so apparent
differences within the displayed standard errors should not be interpreted as
full-benchmark conclusions. Use `eval_server.sh ... full` for complete GSM8K
and aggregate MMLU-Pro evaluation.
