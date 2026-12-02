# Muse Spark Open with QuantSuite

This page shows how to serve Muse Spark Open
(`meta-models/Muse-Spark-Open-816B-A42B`) in vLLM with a QuantSuite recipe.
For installation, see [`../README.md`](../README.md#install) and
[`../examples/README.md`](../examples/README.md).

## Requirements

- vLLM `>=0.33,<0.34`. Muse Spark Open first ships in vLLM 0.33.0.
- NVIDIA GPUs with compute capability 9.0 or newer. On ROCm the plugin leaves
  vLLM's Muse Spark Open model unchanged, and that model does not accept
  `--quantization quant_suite`.
- The BF16 checkpoint `meta-models/Muse-Spark-Open-816B-A42B`. QuantSuite
  quantizes an unquantized checkpoint while it loads. Pre-quantized
  checkpoints, such as `meta-models/Muse-Spark-Open-816B-A42B-NVFP4`, carry
  their own quantization config, which vLLM does not combine with
  `--quantization quant_suite`.
- Enough GPU memory for the BF16 weights, about 1.64 TB. With tensor
  parallelism over 8 GPUs that is about 1.64 TB / 8 = 205 GB of weights per
  GPU, plus the KV cache and activations, so each GPU needs at least 288 GB:
  for example one 8-GPU B300 node, or two 4-GPU GB300 trays in one NVLink
  domain.

## What the plugin changes

Installing `quant_suite_vllm` points vLLM's `MuseSparkForConditionalGeneration`
registry entry at a subclass that accepts `--quantization quant_suite`. Linear
layers that match a `linear_recipe` pattern use QuantSuite. Routed-expert layers
that match a `moe_recipe` pattern use the QuantSuite MoE method and keep the
model's post-expert finalize (per-route RMSNorm, then the weighted top-k
reduction). Everything else runs as in vLLM. No `--trust-remote-code` is needed.
See the Muse Spark Open paragraph in [`../README.md`](../README.md) for details.

## Recipe

Every decoder layer of Muse Spark Open is a mixture-of-experts layer, with no
dense MLP and no shared expert. The module names below are the prefixes vLLM
builds for the model; patterns follow the rules in
[Writing a recipe for vLLM](../README.md#writing-a-recipe-for-vllm).

| Pattern | Module | QuantSuite method |
| --- | --- | --- |
| `.*\.self_attn\.qkv_proj` | fused Q, K, V and attention output-gate projection | Linear |
| `.*\.self_attn\.o_proj` | attention output projection | Linear |
| `.*\.feed_forward\.experts` | routed experts | MoE |

These modules always stay on vLLM's own implementation, whatever the recipe
matches:

| Module | Reason |
| --- | --- |
| `feed_forward.router` | FP32 router, built without a quantization config |
| `feed_forward.pooler`, `feed_forward.unpooler` | expert input and output projections, built without a quantization config |
| `vision_projection`, vision and audio towers | built without a quantization config |
| `embed_tokens`, `lm_head` | embeddings; QuantSuite handles only Linear, MoE and attention layers |

Do not add an `attention_recipe`; see [Not supported](#not-supported).

This recipe applies fake MXFP8 to the attention projections and the routed
experts:

```yaml
linear_recipe:
  '.*\.self_attn\.(qkv_proj|o_proj)$':
    activation: fake_mxfp8
    weight: fake_mxfp8
    bias: none
moe_recipe:
  '.*\.feed_forward\.experts$':
    a1: fake_mxfp8
    w13: fake_mxfp8
    a2: fake_mxfp8
    w2: fake_mxfp8
```

Save it as `muse_spark_open_mxfp8.yaml` and pass its path with
`--hf-overrides '{"quantization_config_file": ...}'`, as described in
[Recipe transport](../README.md#recipe-transport).

## Launch

On one 8-GPU node:

```bash
VLLM_PLUGINS=quant_suite VLLM_ENGINE_READY_TIMEOUT_S=<SECONDS> \
  vllm serve meta-models/Muse-Spark-Open-816B-A42B \
  --quantization quant_suite \
  --hf-overrides '{"quantization_config_file":"/path/to/muse_spark_open_mxfp8.yaml"}' \
  --tensor-parallel-size 8 \
  --attention-backend FLASHINFER \
  --language-model-only \
  --skip-mm-profiling \
  --reasoning-parser muse \
  --tool-call-parser muse \
  --enable-auto-tool-choice
```

- `VLLM_PLUGINS=quant_suite` loads only this plugin; omit it to load every
  installed vLLM plugin.
- Loading about 1.64 TB of weights can take longer than vLLM's default engine
  startup timeout of 600 seconds. Set `VLLM_ENGINE_READY_TIMEOUT_S` above the
  time your storage needs to load the checkpoint.
- `--attention-backend` must not be `CUSTOM`. Attention is not quantized.
- `--language-model-only` serves text only, and `--skip-mm-profiling` skips
  multimodal memory profiling at startup.
- `--reasoning-parser muse` separates the reasoning from the answer;
  `--tool-call-parser muse` with `--enable-auto-tool-choice` parses tool calls.
- Muse Spark Open supports a context of up to 1M tokens. Set `--max-model-len`
  to what your KV-cache memory allows; long reasoning at `high` and `xhigh`
  effort needs a large value.

On two nodes with four GPUs each, keep `--tensor-parallel-size 8` and add vLLM's
multiprocessing multi-node flags. The recipe file and checkpoint must be
readable at the same paths on both nodes. Set `VLLM_ENGINE_READY_TIMEOUT_S` on
node 0 as above. Set `--distributed-timeout-seconds` to the same value on both
nodes, since the default 600 second distributed timeout can also expire while
the nodes load weights. `<PORT>` is any free port on node 0:

```bash
# Node 0, which serves the API.
VLLM_PLUGINS=quant_suite VLLM_ENGINE_READY_TIMEOUT_S=<SECONDS> \
  vllm serve meta-models/Muse-Spark-Open-816B-A42B \
  <arguments above> \
  --nnodes 2 --node-rank 0 \
  --master-addr <NODE_0_IP> --master-port <PORT> \
  --distributed-timeout-seconds <SECONDS>

# Node 1.
VLLM_PLUGINS=quant_suite \
  vllm serve meta-models/Muse-Spark-Open-816B-A42B \
  <arguments above> \
  --nnodes 2 --node-rank 1 \
  --master-addr <NODE_0_IP> --master-port <PORT> \
  --distributed-timeout-seconds <SECONDS> \
  --headless
```

## Requests and evaluation

- **Reasoning effort.** Set `reasoning_effort` to `low`, `medium`, `high` or
  `xhigh` per request, either as the top-level field or in
  `chat_template_kwargs`. The chat template defaults to `xhigh`. To change the
  server default, pass
  `--default-chat-template-kwargs '{"reasoning_effort": "high"}'`; request
  values take precedence. For reproducible evaluations, fix the effort.
- **Output budget.** At `high` and `xhigh` effort the reasoning can be long. Set
  `max_tokens` and `--max-model-len` large enough that responses are not cut
  off before the final answer.
- **Sampling defaults.** With the default `--generation-config auto`, vLLM
  takes its default sampling parameters from the checkpoint's
  `generation_config.json`; request fields override them, and
  `--generation-config vllm` uses vLLM's defaults instead. If that file sets
  `max_new_tokens`, it caps output tokens for every request. The model card
  recommends `temperature=1.0`, `top_p=1.0` and no top-k.
- **Startup warning.** With `--reasoning-parser muse`, vLLM logs
  `Auto-initialization of reasoning token IDs failed`. The `muse` parser does
  not define reasoning start and end strings, so vLLM rejects requests that set
  `thinking_token_budget`. Reasoning and tool-call parsing are unaffected.

## Not supported

- **Attention recipes and the `CUSTOM` backend.** A recipe that quantizes Q, K,
  V or attention weights needs QuantSuite's `CUSTOM` attention backend, which
  is selected for the whole model and does not support sliding-window
  attention. Most Muse Spark Open layers use a 2048-token sliding window.
- **Data parallelism or prefill context parallelism above 1.** The QuantSuite
  MoE method on Muse Spark Open's expert layers requires both sizes to be 1.
- **EPLB and MoE LoRA**, which vLLM's Muse Spark Open MoE finalize rejects.
- **MegaMoE** (`--moe-backend deep_gemm_mega_moe`), which vLLM supports for
  this model only with BF16 or NVFP4.
- **Expert parallelism** is not validated with the QuantSuite MoE method; use
  plain tensor parallelism.
- **ROCm** and **pre-quantized checkpoints**; see [Requirements](#requirements).
