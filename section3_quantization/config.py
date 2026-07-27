"""
Configuration for the quantization benchmark, as a small typed dataclass
+ argparse wiring, so model/prompt/settings changes don't require
editing the benchmark logic itself.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import List

DEFAULT_PROMPTS: List[str] = [
    "Explain what a REST API is to a complete beginner in 3 sentences.",
    "Write a short, polite email asking a colleague to review a pull request.",
    "What are the main trade-offs between SQL and NoSQL databases?",
    "Summarize the plot of a story about a courier who discovers a hidden city.",
    "Give me 3 tips for writing clear, testable unit tests.",
]


@dataclass(frozen=True)
class BenchmarkConfig:
    """All tunables for a benchmark run.

    Defaults to Qwen2.5-1.5B-Instruct, small enough for a single
    consumer GPU (e.g. a free Colab T4/L4). Swap `model_id` for
    Llama-3.2-1B/3B-Instruct or Mistral-7B-Instruct given more VRAM.
    """

    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_new_tokens: int = 128
    prompts: List[str] = field(default_factory=lambda: list(DEFAULT_PROMPTS))
    output_markdown_path: str = "benchmark_output.md"
    output_json_path: str = "benchmark_output.json"


def parse_args(argv: List[str] | None = None) -> BenchmarkConfig:
    parser = argparse.ArgumentParser(description="fp16 vs. 4-bit (NF4) LLM benchmark")
    parser.add_argument("--model-id", default=BenchmarkConfig.model_id)
    parser.add_argument("--max-new-tokens", type=int, default=BenchmarkConfig.max_new_tokens)
    parser.add_argument("--output-markdown", default=BenchmarkConfig.output_markdown_path)
    parser.add_argument("--output-json", default=BenchmarkConfig.output_json_path)
    args = parser.parse_args(argv)

    return BenchmarkConfig(
        model_id=args.model_id,
        max_new_tokens=args.max_new_tokens,
        output_markdown_path=args.output_markdown,
        output_json_path=args.output_json,
    )
