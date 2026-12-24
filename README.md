# loop-upcycle

**Run the middle of a pretrained decoder more than once.** Choose one to eight passes per request, stop individual tokens early, and inspect each prediction in a browser.

A 30-layer checkpoint with a 16-layer core runs through **62 layer applications** at three passes. All three passes reference the same 16 sets of weights. Extra passes cost compute, and the KV policy determines how much additional history the model stores.

[Quickstart](#quickstart) · [Architecture](#where-the-loops-go) · [Training](#train-the-bridge) · [Studio](#hackathon-walkthrough) · [HTTP API](#http-api) · [GSM8K on T4](#gsm8k-on-t4) · [Measurements](#measurements) · [Compatibility](#compatibility)

## Quickstart

Use Python 3.10 or later. Install the PyTorch build for your device first if you need a particular CUDA runtime. The commands below assume a POSIX shell in the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[serve,train,dev]'
loop-upcycle demo --demo-tiny
```

Open [Loop Studio](http://127.0.0.1:8000/). The offline demo builds a seeded four-layer Hugging Face Llama and a character tokenizer locally. Its output is arbitrary. Use it to inspect actual model execution, caching and the UI. The page loads while Torch starts. Controls become available when the model is ready.

For pretrained text generation, stop the demo with Ctrl+C and run the following commands. The first run downloads the checkpoint.

```bash
export MODEL=HuggingFaceTB/SmolLM2-135M-Instruct
loop-upcycle inspect "$MODEL" --loops 3
python examples/01_quickstart_retrofit.py
loop-upcycle demo --model "$MODEL" --bridge per_token_update_gate
```

The base install `pip install -e .` covers inference, inspection, adapter creation and benchmarks. Add `[train]` for PEFT and datasets, `[serve]` for the API and Studio, and `[wandb]` for opt-in Weights & Biases logging. Install the serve, train and dev extras together for the test suite.

### Wrap an existing HF model

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from loop_upcycle import LoopedCausalLMWrapper, LoopedTransformerConfig

name = "HuggingFaceTB/SmolLM2-135M-Instruct"
base = AutoModelForCausalLM.from_pretrained(name).eval()
tok = AutoTokenizer.from_pretrained(name)
ids = tok("The capital of France is", return_tensors="pt").input_ids
cfg = LoopedTransformerConfig(
    prelude_end=7,
    core_end=23,
    num_loops=3,
    bridge_type="block_attnres_lowrank",
    block_size=2,
    gate_rank=64,
)
with torch.inference_mode():
    expected = base(ids, use_cache=False).logits
    model = LoopedCausalLMWrapper(base, cfg).eval()
    torch.testing.assert_close(model(ids, num_loops=1).logits, expected, atol=1e-4, rtol=1e-4)
    for depth in (1, 3):
        reply = model.generate(ids, loop_depth=depth, max_new_tokens=16)
        print(depth, tok.decode(reply[0], skip_special_tokens=True))
```

**Why do the outputs match?** Block AttnRes restarts from the prelude each pass. Both halves of every up-projection start at exactly zero. In evaluation mode that makes each pass an identity retrofit until you train the bridge. With any bridge, one pass skips the bridge entirely. Training LoRA can change the one-pass backbone. More passes alone do not establish a reasoning gain.

## Where the loops go

```mermaid
flowchart LR
    A["Tokens"] --> B["Prelude · once"]
    B --> C["Shared core"]
    C --> D["Coda · once"]
    D --> E["Norm + LM head"]
    C -->|"active tokens"| F["Bridge"]
    F -->|"another pass"| C
    B -.->|"anchor"| F
    style B fill:#D9E9FE,stroke:#5078AE,color:#102A43
    style C fill:#D8F6E6,stroke:#459C79,color:#173F33
    style F fill:#FFF0CF,stroke:#B78B47,color:#523A14
    style D fill:#E9DEFB,stroke:#8166B3,color:#301E52
```

The Python config uses half-open boundaries. The CLI accepts **counts**. Defaults put `floor(L/4)` layers on each side and keep the remainder in the core.

| Segment | Python slice | SmolLM2-135M | Visits at R = 3 |
| --- | --- | ---: | ---: |
| Prelude | `layers[:prelude_end]` | 7 | 7 |
| Core | `layers[prelude_end:core_end]` | 16 | 48 |
| Coda | `layers[core_end:]` | 7 | 7 |
| Total | | **30 stored** | **62 executed** |

For a token that exits at pass $r$, effective depth is $P + rC + D$. The Studio headline uses the requested maximum. Its FLOPs multiplier divides effective depth by stored depth. This proxy omits gate work, sparsity, context-dependent attention costs and probe overhead.

### Pick a bridge

| `bridge_type` | Input on later passes | Parameters and behavior |
| --- | --- | --- |
| `prelude_anchor` | RMSNorm of the prelude plus a gated prior state | A per-pass vector starts at zero. `anchor_mode="add"` uses unit weight. Both modes learn a norm scale. |
| `block_attnres_lowrank` | Restart from the prelude and inject summaries sideways | Each core layer attends to the previous pass's block outputs. Four independent low-rank paths control Q, K, V and the MLP or MoE input. |
| `per_token_update_gate` | Reuse the previous state and interpolate toward the new core output | One sigmoid write gate per position and pass, initialized with bias −4. Initial update fraction is about 1.8%. |

The block summary uses a learned query for each layer, scaled dot products with RMS-normalized keys, a softmax across blocks, and the original block outputs as values. Only the immediately preceding pass supplies memory. Use at least two blocks for trainable attention preferences. A one-block softmax is constant.

Each path applies a down-projection to the concatenated current input and memory, then SiLU and a zero-initialized up-projection. Its outputs $f,g$ yield $(1-\tanh f)x + \tanh(g)m$. The memory half of the down-projection starts with a smaller scale to accommodate large raw residuals. Native decoder code still runs normalization, attention, residuals, routing and the feed-forward computation.

### Stop individual tokens

```python
with torch.inference_mode():
    out = model(
        ids,
        num_loops=4,
        kv_policy="token_selective",
        use_cache=True,
        exit_criterion="latent_convergence",
        early_exit_threshold=0.02,
        return_loop_telemetry=True,
    )
    trace = out.loop_telemetry
    print(trace["exit_loop"][0].tolist())
    print(trace["step_deltas"][0, -1].tolist())
    print(trace["top_probs"][0, -1, :, :3])
```

The first pass compares the core output with the prelude. Later passes compare consecutive core states. Latent convergence halts when the L2 step divided by the previous state's L2 norm plus epsilon falls below the threshold. Zero disables this rule.

For entropy-based exit, pass `exit_criterion="logit_entropy", entropy_threshold=0.6, confidence_threshold=0.95`. Either low entropy in nats or high maximum probability triggers exit. The defaults of 0 and 1 disable both checks. Intermediate decisions use a logit lens through the final norm and tied or untied LM head. The last displayed distribution for each position uses its actual coda output. Intermediate estimates can be poorly calibrated. A small delta can also reflect a closed gate.

| Trace key | Shape | Meaning |
| --- | --- | --- |
| `exit_loop` | B × T | Final one-based pass, zero on padding |
| `step_deltas`, `relative_deltas` | B × T × R | Raw L2 change and normalized change |
| `loop_entropies` | B × T × R | Predictive entropy in nats |
| `gate_openness` | B × T × R | Mean absolute modulation or sigmoid write fraction |
| `top_ids`, `top_probs` | B × T × R × 5 | Leading candidates in descending probability order |

Unused slots are zero, with −1 for unused IDs. Read through `exit_loop` only. Each generated token in Studio carries the trace of the context position that predicted it. Full telemetry runs extra projections and softmaxes. Leave it off for throughput measurements.

### KV state and sparse execution

A token that finishes early keeps its hidden state. Later core passes gather the active positions **before** QKV and MLP projections. The full ordered attention history stays visible to later queries. In full, selective and hybrid modes, missing deeper positions fall back to the first-pass keys and values. The last-loop policy retains each position's most recent executed pass.

| Policy | Persistent KV positions per core layer, per sequence | Intended use |
| --- | --- | --- |
| `per_loop_full` | Up to $RT$ | Independent history. Reference for comparing cached and recomputed generation. |
| `hybrid_shared_window` | Up to $T+(R-1)\min(T,W)$ | Global pass-one history plus recent pass-specific keys. Default $W=512$. |
| `last_loop_only` | $T$ | Every pass reads the final stored prefix. Current positions are replaced as they advance. |
| `token_selective` | $T+\sum_{r=2}^{R} A_r$ | Extra slots only for the $A_r$ positions active on pass $r$, plus compact indices. |

Prelude and coda each retain one history. The hybrid mask chooses the local window independently for each query, including prompts spanning the boundary. Hybrid and last-loop policies intentionally change attention history. Last-loop prefill operates on a chunk before retaining its final keys, so chunk boundaries can affect the result. With few exits, selective indices can cost more memory than a dense cache. Gathering fewer tokens can reduce projection work while increasing wall time on small batches.

```python
with torch.inference_mode():
    first = model(ids, use_cache=True, num_loops=3, kv_policy="hybrid_shared_window")
    token = first.logits[:, -1].argmax(-1, keepdim=True)
    second = model(token, past_key_values=first.past_key_values, num_loops=3)
    print(second.past_key_values.entries, second.past_key_values.bytes)
```

Use one cache per sequence batch and fixed inference settings. Supply only the new suffix on subsequent calls. Use left padding for batched generation and a two-dimensional padding mask. The wrapper builds additive four-dimensional masks and absolute cache positions internally. Discard the cache after a failed forward. The cache reports tensor payloads including selective indices. Activations, temporary attention buffers, padding masks and Python objects are excluded.

## Train the bridge

Create a checkpoint, then use its directory as the training input. For this 30-layer example the split counts must sum to 30.

```bash
loop-upcycle upcycle HuggingFaceTB/SmolLM2-135M-Instruct \
  --output ./initial --bridge block_attnres_lowrank \
  --prelude 7 --core 16 --coda 7 --gate-rank 16 --block-size 2

loop-upcycle train --model ./initial --dataset synthetic --output ./trained \
  --warmup-steps 30 --joint-steps 70 --lora-r 8 --max-loops 3 \
  --max-length 256 --batch-size 1 --supervision-weight 0.1 \
  --contraction-weight 0.0001

loop-upcycle serve --model ./trained --port 8000
```

1. **Gate warmup** freezes the backbone. Only bridge parameters update. Zero up-projections delay gradients to the down-projections and block queries until the gates move.
2. **Joint refinement** attaches PEFT LoRA to `q_proj,v_proj` by default. Set `--target-modules qkv_proj` for a compatible fused decoder. Use `--lora-r 0` to skip installing new LoRA weights, or `--joint-steps 0` to finish after warmup.

The default curriculum samples a uniform depth from 1 to `--max-loops` per batch. A depth-one warmup batch records a baseline and has no gate gradient. Use `--no-sample-loop-depth` for a fixed depth. Cosine decay follows a short linear warmup. Logs record the scheduled rate and the applied rate, capped at $0.05/\lVert\nabla L\rVert_2$ for high-gradient batches. Gradients are scaled before norm accumulation and clipped to unit norm. Nonfinite values abort training.

Optional deep supervision adds mean intermediate coda cross-entropy. Contraction regularization penalizes increases in consecutive L2 steps. Checkpointing recomputes whole core passes during backpropagation. Boundary states and block memories still consume space. For limited VRAM, begin with a small model, short sequences, rank 8 or 16 and batch size one. Use `--dtype bfloat16` on supported hardware. Measure memory before increasing context or depth. No fixed 12 GB or 24 GB fit is guaranteed.

### Data and checkpoints

Choose `synthetic` for generated reasoning pairs, `gsm8k` for the training split of `openai/gsm8k`, or a local JSONL path. Use one object per line.

```json
{"prompt":"If x = 5, what is 3x + 1?\n","completion":"16"}
{"question":"How many sides does a triangle have?","answer":"3"}
{"text":"A complete training document with next-token targets."}
```

Prompt tokens are masked for paired data. Long examples are truncated from the left to keep targets. Logs append to `train.jsonl`. Add `--wandb-project NAME` to opt into external logging. The training output contains the latest adapter weights and metadata, without optimizer state.

```python
from loop_upcycle import LoopedCausalLMWrapper

model.save_pretrained("adapter")
restored = LoopedCausalLMWrapper.from_pretrained("adapter", base_model=base)
```

The portable pair is `loop_config.json` and `loop_adapters.safetensors`. Load it onto the **same base revision**. Architecture and shape checks cannot detect different weights of the same shape. Local paths must remain resolvable or be overridden with `base_model=`. For Hub distribution, upload just these two files and load the adapter repository ID with `from_pretrained`. Publish the exact base ID and revision alongside them.

For a trained LoRA adapter, `restored.merge_lora()` folds its low-rank deltas into the backbone in place. Save that backbone with `restored.base_model.save_pretrained("merged-base")`, then save the remaining bridge separately. Pass the merged backbone explicitly when reloading. The recurrent control flow always requires the wrapper.

Adapter size depends on the bridge. With four two-layer paths per core layer, the low-rank weight count is approximately $16 C d k$ at hidden width $d$ and rank $k$, plus biases and queries. Reduce `--gate-rank` to shrink a large checkpoint. Parameter storage stays fixed as the requested depth changes.

## Hackathon walkthrough

1. Start `loop-upcycle demo --demo-tiny` and visit [localhost](http://127.0.0.1:8000/). Pick a prompt and run the comparison at three passes. The arena sends the identical encoded prompt to both runs.
2. Select **Per-token update**, switch the cache to **Token selective**, and vary the exit threshold. Click a colored token. The inspector shows the top five candidates at each executed pass and the chart plots that position's step sizes. Try a threshold around the observed relative deltas.
3. Switch to **Block AttnRes** to see how a fresh zero-initialized bridge behaves. A newly selected strategy uses fresh bridge parameters on the same backbone. The loaded bridge retains its weights.
4. Launch `loop-upcycle demo --model ./trained` after training. Repeat the same prompts. Compare correctness, latency and cache size together.
5. While the server is running, try `python examples/04_hackathon_agent_hook.py`. Its transparent prompt heuristic chooses a maximum depth. The halting rule can still stop sooner.

Studio uses vanilla JavaScript with Tailwind and Chart.js from CDNs. Local CSS and an SVG chart work with the CDNs blocked. No npm install or build step is needed. The page calls only the local API for inference. The CDN scripts execute in the page, so block them for offline or sensitive use.

## HTTP API

The service implements text chat completions with one choice, greedy or temperature/top-p sampling, stop strings, usage counts and SSE. It supports text messages and local model selection. It does not implement tools, multimodal content, beams or the Responses API. [Interactive API docs](http://127.0.0.1:8000/docs) are served with the app.

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "loop-upcycle",
    "messages": [{"role":"user","content":"Compute 17 times 23."}],
    "max_tokens": 24,
    "temperature": 0,
    "loop_config": {
      "loop_depth": 3,
      "kv_policy": "token_selective",
      "early_exit_threshold": 0.02,
      "return_telemetry": true
    }
  }'
```

Set `"stream": true` at the top level and use `curl -N` for token deltas. Add `"stream_options": {"include_usage": true}` for a final usage event. Clients using the OpenAI Python SDK can supply the extension in `extra_body={"loop_config": {"loop_depth": 3}}`. The constant alias `loop-upcycle` and the loaded ID returned by the model list both work.

| Route | Purpose |
| --- | --- |
| `GET /` | Single-file Studio |
| `GET /v1/models` | Loaded model ID |
| `POST /v1/chat/completions` | Nonstreaming JSON or `data:` events ending in `[DONE]` |
| `GET /api/model-info` | Split, parameter count, parameter bytes, device, depth and recent gate statistics |
| `POST /api/compare` | Paired greedy runs, with optional live events |
| `POST /api/telemetry` | One traced run using the comparison request format |
| `GET /api/telemetry` | Most recent traced result held in this process |

```bash
curl -sS http://127.0.0.1:8000/api/compare \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"What is 13 plus 29?","loop_depth":3,"max_tokens":12}'
```

Each comparison reports wall time, time to first token, peak memory, retained KV bytes, output text and predictions. These end-to-end measurements include telemetry and formatting. Comparisons run sequentially to isolate each cache and memory reading.

**Deployment scope.** The default bind address is `127.0.0.1`. The service is a single-user, single-process server with serialized inference. It has no authentication, rate limiter or tenant separation. The latest trace can include generated text. Keep it local or add access controls and request limits before exposing it. Use one worker per resident model. `--max-context` limits combined input and output tokens, capped at the checkpoint's configured context length. Validate the model and adapter directories you load.

## GSM8K on T4

On 186 held-out GSM8K training questions, the same loop-trained Qwen3.5-0.8B checkpoint solved **67 questions at one pass and 67 at three passes**. Three passes fixed four answers and lost four. Total generation time rose from 381 to 713 seconds. Peak allocated memory for batches of up to four rose from 1.614 to 1.699 GiB. A separate one-pass LoRA solved 65 questions.

This single-seed comparison found no clear accuracy gain from adding inference passes. The official test split was untouched. [Read the paired results, timing caveat and reproduction instructions](benchmarks/gsm8k-t4/README.md).

Use [the pilot notebook](benchmarks/gsm8k-t4/01_pilot.ipynb) for training and [the confirmation notebook](benchmarks/gsm8k-t4/02_confirm.ipynb) for frozen evaluation. Both contain a text-only hybrid backend for Qwen3.5. The package CLI can inspect this architecture. Its recurrent state and notebook adapters require the notebook backend for execution.

## Measurements

The table shows one CPU run with the pretrained [SmolLM2-135M-Instruct checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`. It used one thread, FP32, PyTorch 2.8.0, Transformers 4.57.6, a 19-token prompt, six greedy decode steps, full per-loop caching and disabled early exit. The untrained rank-64 Block AttnRes wrapper stored 576,156,928 parameter bytes at every depth, including 38,096,896 bridge bytes.

| R | Effective layers | Time to first token | Tokens/s incl. prefill | Retained KV | Max absolute logit error vs base |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 30 | 150 ms | 10.73 | 1,080 KiB | 0 |
| 2 | 46 | 250 ms | 6.37 | 1,656 KiB | 0 |
| 3 | 62 | 294 ms | 5.25 | 2,232 KiB | 0 |
| 4 | 78 | 401 ms | 3.94 | 2,808 KiB | 0 |

The equivalence check uses all prompt logits. On Transformers 5.27.1 the maximum absolute error on the same input was approximately 0.0000482. Timing depends on CPU load, runtime and kernels. These measurements establish the cost and initialization behavior. Assess reasoning on held-out data after training.

To repeat the microbenchmark, set `OMP_NUM_THREADS=1` before starting Python and use the wrapped model from the Python quickstart.

```python
from loop_upcycle.eval import profile

sample = tok(
    "A train travels 90 km in 1.5 hours. Calculate its average speed.", return_tensors="pt"
).input_ids.to(model.device)
for r in range(1, 5):
    with torch.inference_mode():
        model(sample, num_loops=r)
    print(profile(model, sample, r, "per_loop_full", max_tokens=6, threshold=0.0))
```

### Run a benchmark matrix

```bash
loop-upcycle bench --model tiny --loops 1,2,3,4 --samples 1 \
  --max-tokens 4 --output ./smoke-results

loop-upcycle bench --model ./trained --loops 1,2,3,4 \
  --kv-policies per_loop_full,hybrid_shared_window,last_loop_only,token_selective \
  --nodes 10 --hops 4 --samples 10 --early-exit-threshold 0.02 \
  --max-tokens 12 --seed 17 --output ./results
```

Read `benchmark.md` for the table and `benchmark.json` for per-case predictions, answers, metrics and convergence traces. Every cell uses the same prompts and seed. The profiler times a fixed-length generation on the first graph case. Accuracy uses each task's first nonempty output line, stripped and case-folded, with an exact answer match. Scores range from 0 to 1.

| Group | Tasks | Interpretation |
| --- | --- | --- |
| Manipulation | Directed graph shortest path, modular variable tracing, maximum parenthesis depth, Python operator repair | Tests multi-step transformation of supplied information. Generated code is never executed. |
| Capacity | Country capitals | Small closed-book factual control. Eight facts cycle if more are requested. |
| Retrieval | In-prompt key-value lookup | Checks copying a supplied value independently of stored factual knowledge. |

Use `--dataset heldout.jsonl` to append your own evaluation cases. Keep prompts disjoint from training and use a new seed. For example, each line can have the following structure.

```json
{"name":"heldout_math","group":"manipulation","prompt":"Only the result. What is 41 + 8?\n","answer":"49"}
```

CUDA reports peak allocated tensor memory. CPU reports process RSS and MPS reports current allocated tensor memory sampled every 5 ms, so brief peaks can be missed. CPU RSS includes the interpreter and allocator. A separate instrumented forward computes mean step sizes. The average pass count includes prefill and subsequent processed tokens.

For teacher-forced perplexity across cache policies, run `LOOP_MODEL=./trained python examples/03_compare_kv_policies.py`. Set `LOOP_TEXT` to a longer test passage to cross the local window. Run `python examples/02_train_upcycle_lora.py` for a shorter training example.

## Compatibility

The wrapper targets decoder-only models exposing `model.embed_tokens`, `model.layers`, `model.norm` and `lm_head`. It delegates the decoder layer forward to the original implementation with rotary embeddings, explicit masks and a cache parameter chosen from the layer's signature. It uses temporary module views to route distinct gated inputs to the original projections. It does not patch a global model class.

| Tested family | Coverage |
| --- | --- |
| Llama | Tiny eager and SDPA fixtures, real SmolLM2-135M-Instruct inference and a three-step gate + LoRA training smoke run |
| Qwen2, Qwen3 | Tiny dense and MoE decoders. Qwen2.5 checkpoints using the Qwen2 architecture follow the same path. |
| Gemma, Gemma 2 | Embedding scaling, sliding windows and final softcapping where configured |
| Mistral, Mixtral | Local attention and, for Mixtral, independent router input gating |
| Phi-3 | Contiguous fused QKV with grouped-query widths |

Scope is a single device with eager or SDPA attention. The fused path evaluates the original projection three times and selects the corresponding contiguous output ranges. Interleaved heads, custom tensor parallelism, multimodal stacks, recurrent state-space layers, FlashAttention-only kernels and sharded device maps require architecture-specific integration. The model must fit on one device. Explicit attention masks can require quadratic prefill memory. Dynamic caches and sparse per-row gathers prioritize transparent behavior over optimized serving throughput.

### Verification

```bash
python -m pip install -e '.[train,serve,dev]'
pytest -v
ruff check
ruff format --check
LOOP_MODEL=tiny python examples/01_quickstart_retrofit.py
python -m build
```

The CPU tests use local synthetic configurations and require no Hub downloads. Coverage includes one-pass equivalence at `atol=rtol=1e-4`, fused projections, MoE routing, gradient checkpointing and clipping, sparse execution counts, chunked prefill, cache limits, bit-exact adapter reloads, LoRA merge, HTTP streaming and CLI workflows.

The tested Python 3.12 environment used PyTorch 2.8.0 CPU. The version matrix covered Transformers 4.45.2 with PEFT 0.13.2, 4.57.6 with PEFT 0.18.1, and 5.27.1 with PEFT 0.22.0. Install matching versions together when reproducing older APIs. Qwen3 tests are collected when the corresponding classes exist. GPU memory and timing need separate validation on your hardware.

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). Pretrained checkpoints, datasets and redistributed adapters remain subject to their respective terms. This repository contains no model weights.
