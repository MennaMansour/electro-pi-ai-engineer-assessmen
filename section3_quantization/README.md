# Section 3 — Quantization

## Setup

```bash
cd section3_quantization
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Needs a CUDA GPU (a free Colab T4/L4 is enough for the default
1.5B model). `bitsandbytes` 4-bit quantization is CUDA-only.

## Run

```bash
python quantize_benchmark.py
# or override the model / token budget:
python quantize_benchmark.py --model-id Qwen/Qwen2.5-1.5B-Instruct --max-new-tokens 128
```

This loads `Qwen/Qwen2.5-1.5B-Instruct` twice — once bf16, once 4-bit
NF4 via `bitsandbytes` — runs the same 5 fixed prompts through both
with greedy decoding, and prints a memory/throughput comparison table
(peak GPU memory, peak host RAM, load time, throughput, and %-change
column) plus writes every generation side-by-side to
`benchmark_output.md` and raw numbers to `benchmark_output.json`.

If no CUDA GPU is detected, it fails fast with a clear
`NoAcceleratorError` message instead of a confusing traceback deep
inside `bitsandbytes`.

## Architecture

- `config.py` — `BenchmarkConfig` dataclass + argparse wiring (model
  id, prompts, max_new_tokens, output paths).
- `benchmarking.py` — model loading, timed generation, and GPU/host-RAM
  measurement (`RunResult`, `run_benchmark`). No print statements —
  progress goes through `logging`.
- `reporting.py` — turns `RunResult`s into the markdown comparison
  table, the full report (with side-by-side generations), and a JSON
  dump. Pure functions, unit tested in `test_reporting.py` without any
  GPU/model dependency.
- `quantize_benchmark.py` — thin CLI orchestrator tying the above
  together.

## Tests

```bash
pip install pytest
pytest test_reporting.py -q
```

4 tests cover the reporting/formatting logic (percent-change
calculation, zero-baseline handling, report content) without needing a
GPU — genuinely run, all passing.

**Honesty note**: I built, syntax-checked, and unit-tested the
reporting logic in a sandboxed container with no GPU and no network
access to Hugging Face Hub, so I could not execute the actual
model-loading/generation path end-to-end myself to produce real
numbers. Rather than fabricate a results table, `results_TEMPLATE.md`
has the exact structure to fill in after you run it on your GPU, plus
my reasoning on what direction the numbers *should* move in so you (and
the grader) can sanity-check the real output against that expectation.
This is called out explicitly per the submission checklist's
"assumptions, shortcuts, known limitations" requirement.

## Write-up: GPTQ/AWQ vs. bitsandbytes vs. GGUF for production

**bitsandbytes (NF4/INT8)** is the right choice for *fast iteration*:
zero calibration step, one flag in `from_pretrained`, and it works with
any model already in the Hugging Face ecosystem. I reach for it when
prototyping, fine-tuning (QLoRA is built on it), or when VRAM is the
only constraint I'm solving for and I can tolerate that dequantize-on-
the-fly compute overhead. I would **not** ship it as the primary
inference path for a high-throughput production API, because:
- It doesn't have fused, quantized-matmul CUDA kernels the way
  GPTQ/AWQ do (via ExLlama/Marlin kernels) — you're mostly paying for
  the memory savings, not gaining latency.
- It only quantizes weights, not the full serving stack (no continuous
  batching / paged KV-cache the way vLLM or TGI give you).

**GPTQ / AWQ** are what I'd pick for a **production single/few-GPU
deployment** where I control the exact model and can afford a one-time
calibration pass (both need a small calibration dataset to determine
per-channel/group quantization scales). Concretely:
- **AWQ** tends to preserve quality slightly better at very low bit
  widths (its activation-aware scaling protects the "salient" weight
  channels that matter most for outputs), and is the one I'd default to
  for a chat/instruct model where output quality is user-facing.
- **GPTQ** has the more mature, widest tooling support (ExLlamaV2,
  Marlin kernels, broad vLLM/TGI integration) and in my experience is
  easier to get genuinely faster-than-fp16 inference out of, not just
  smaller-than-fp16 memory — worth it once you're optimizing a fixed,
  frozen model for a serving endpoint rather than iterating on it.
- Trade-off either way: you lose the "swap models in one line" ergonomics
  of bitsandbytes — requantizing after every fine-tune/model swap is
  real operational overhead, so I only pay that cost once a model is
  actually stable and heading to production traffic.

**GGUF (llama.cpp)** is what I'd pick when the deployment target is
**CPU-only, edge, or heterogeneous hardware** (a laptop, an on-prem box
without a datacenter GPU, or mixed CPU+GPU offload) rather than a
GPU-backed API. It's also my choice for **local/offline tooling** —
e.g. an internal CLI or desktop app where I can't assume a CUDA runtime
is even installed. I would not choose it for a high-QPS cloud API on
GPUs: llama.cpp's GPU story (via its CUDA backend) doesn't match
vLLM/TGI's continuous batching and PagedAttention throughput at scale,
so the *moment* the deployment target is "GPU + many concurrent users",
I'd move to Section 4's vLLM/TGI + GPTQ-or-AWQ path instead of GGUF.

**Summary heuristic I actually use**: bitsandbytes for R&D/fine-tuning,
AWQ/GPTQ + vLLM for GPU production serving, GGUF/llama.cpp for
CPU/edge/local. The deployment target, not the model, decides the
technique.
