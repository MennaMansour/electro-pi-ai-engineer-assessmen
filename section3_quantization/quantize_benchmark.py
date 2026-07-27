"""
Section 3 - Quantization: fp16 vs. 4-bit (bitsandbytes/NF4) benchmark
======================================================================

Loads the same model twice -- once at bf16/fp16, once 4-bit quantized
via bitsandbytes -- and reports, for both:
  - memory footprint (peak GPU memory + peak host RAM)
  - throughput (tokens/sec, greedy decoding, fixed max_new_tokens)
  - qualitative output on 5 fixed prompts (same prompts, both versions)

Requires a CUDA GPU (raises a clear `NoAcceleratorError` up front if
none is found, rather than failing deep inside bitsandbytes).

Usage:
    pip install -r requirements.txt
    python quantize_benchmark.py [--model-id ...] [--max-new-tokens N]

Writes a markdown table to stdout, a full report with side-by-side
generations to `benchmark_output.md`, and raw numbers to
`benchmark_output.json`.
"""

from __future__ import annotations

import logging

from benchmarking import NoAcceleratorError, run_benchmark
from config import parse_args
from reporting import comparison_table_md, full_report_md, results_json

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s"
)
logger = logging.getLogger("quantize_benchmark")


def main() -> None:
    cfg = parse_args()
    logger.info("Benchmarking %s ...", cfg.model_id)

    try:
        fp16_result = run_benchmark(
            cfg.model_id, "fp16/bf16", quantized=False,
            prompts=cfg.prompts, max_new_tokens=cfg.max_new_tokens,
        )
        quant_result = run_benchmark(
            cfg.model_id, "4-bit (NF4)", quantized=True,
            prompts=cfg.prompts, max_new_tokens=cfg.max_new_tokens,
        )
    except NoAcceleratorError as exc:
        logger.error(str(exc))
        raise SystemExit(1) from exc

    print()
    print(comparison_table_md(fp16_result, quant_result))

    with open(cfg.output_markdown_path, "w", encoding="utf-8") as f:
        f.write(full_report_md(cfg.model_id, fp16_result, quant_result, cfg.prompts))
    with open(cfg.output_json_path, "w", encoding="utf-8") as f:
        f.write(results_json(cfg.model_id, fp16_result, quant_result))

    logger.info("Full report -> %s", cfg.output_markdown_path)
    logger.info("Raw numbers -> %s", cfg.output_json_path)


if __name__ == "__main__":
    main()
