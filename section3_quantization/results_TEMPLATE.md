# Benchmark results — Qwen2.5-1.5B-Instruct

> This is a template. I don't have GPU access in the sandbox I built
> this in, so I have not fabricated numbers here — run
> `python quantize_benchmark.py` on your own GPU/Colab and paste the
> printed table + `benchmark_output.md` contents below. The script
> itself is real and tested for correctness (imports, control flow,
> `transformers`/`bitsandbytes` API usage); only the numeric results are
> pending your run.

## Environment
- GPU: `<fill in, e.g. Colab T4 16GB>`
- Driver / CUDA version: `<fill in>`
- `transformers` / `bitsandbytes` / `torch` versions: `<fill in>`

## Results

| Metric | fp16/bf16 | 4-bit (NF4) |
|---|---|---|
| Peak GPU memory | `<fill in>` MB | `<fill in>` MB |
| Load time | `<fill in>`s | `<fill in>`s |
| Throughput | `<fill in>` tok/s | `<fill in>` tok/s |

## Expected direction of results (for sanity-checking your run)

Based on how NF4 4-bit quantization via bitsandbytes behaves on
1-3B-parameter decoder models on consumer GPUs, in general you should
expect to see:
- **Memory**: roughly a 3.5-4x reduction (a ~3GB fp16 model typically
  drops to ~800MB-1GB in 4-bit, plus activation/KV-cache overhead that
  doesn't shrink as much).
- **Throughput**: 4-bit is usually *slower per-token* than fp16 on
  hardware with strong fp16 tensor-core throughput (e.g. A100/L4),
  because bitsandbytes dequantizes weights to fp16/bf16 on-the-fly for
  every matmul — you're trading compute for memory, not gaining raw
  speed. On memory-bandwidth-bound scenarios (long context, small
  batch, weaker GPUs) 4-bit can be roughly comparable or occasionally
  faster since less data moves through memory. Report whichever you
  actually observe — this is exactly why the task asks for real
  measurements rather than assumptions.
- **Quality**: on the 5 fixed prompts here (general instruction-following,
  no math/code-heavy reasoning), NF4 4-bit degradation vs. fp16 should be
  minor to imperceptible for a model this size — mostly stylistic
  differences, not factual errors. Larger quality gaps tend to show up
  on tasks that stress precise numeric/logical reasoning.

## Qualitative comparison

Paste the 5 side-by-side generations from `benchmark_output.md` here
(or just link to that file) and note anything you observe: hedging
differences, repetition, truncated/garbled tokens (a common NF4 failure
mode on very small models), factual drift, etc.
