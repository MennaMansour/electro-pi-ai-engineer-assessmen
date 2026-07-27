"""
Reporting: turns one or two `RunResult`s into a markdown comparison
table, a full markdown report (with side-by-side generations), and a
machine-readable JSON dump -- kept separate from `benchmarking.py` so
report formatting can change without touching measurement logic.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import List

from benchmarking import RunResult


def comparison_table_md(fp16: RunResult, quant: RunResult) -> str:
    def pct_change(base: float, new: float) -> str:
        if base == 0:
            return "n/a"
        return f"{(new - base) / base * 100:+.0f}%"

    rows = [
        ("Peak GPU memory (MB)", fp16.peak_gpu_mem_mb, quant.peak_gpu_mem_mb, "{:.0f}"),
        ("Peak host RAM (MB)", fp16.peak_host_ram_mb, quant.peak_host_ram_mb, "{:.0f}"),
        ("Load time (s)", fp16.load_seconds, quant.load_seconds, "{:.1f}"),
        ("Throughput (tok/s)", fp16.tokens_per_sec, quant.tokens_per_sec, "{:.1f}"),
    ]

    lines = [
        "| Metric | fp16/bf16 | 4-bit (NF4) | Change |",
        "|---|---|---|---|",
    ]
    for name, base, new, fmt in rows:
        lines.append(
            f"| {name} | {fmt.format(base)} | {fmt.format(new)} | {pct_change(base, new)} |"
        )
    return "\n".join(lines)


def full_report_md(model_id: str, fp16: RunResult, quant: RunResult, prompts: List[str]) -> str:
    parts = [
        f"# Benchmark output — {model_id}",
        "",
        comparison_table_md(fp16, quant),
        "",
    ]
    for i, prompt in enumerate(prompts):
        parts.append(f"## Prompt {i + 1}: {prompt}\n")
        parts.append(f"**fp16/bf16:**\n\n{fp16.generations[i]}\n")
        parts.append(f"**4-bit (NF4):**\n\n{quant.generations[i]}\n")
    return "\n".join(parts)


def results_json(model_id: str, fp16: RunResult, quant: RunResult) -> str:
    return json.dumps(
        {"model_id": model_id, "fp16": asdict(fp16), "nf4_4bit": asdict(quant)},
        indent=2,
    )
