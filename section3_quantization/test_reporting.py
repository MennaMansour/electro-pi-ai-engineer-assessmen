"""
Unit tests for reporting.py -- deliberately independent of torch/
transformers/bitsandbytes/CUDA, so these run anywhere.

Run:
    pip install pytest
    pytest test_reporting.py -q
"""

from __future__ import annotations

from benchmarking import RunResult
from reporting import comparison_table_md, full_report_md, results_json

_FP16 = RunResult(
    label="fp16/bf16", quantized=False, load_seconds=4.2,
    peak_gpu_mem_mb=3100.0, peak_host_ram_mb=1500.0,
    tokens_per_sec=28.5, total_new_tokens=640,
    generations=["gen a", "gen b"],
)
_NF4 = RunResult(
    label="4-bit (NF4)", quantized=True, load_seconds=6.1,
    peak_gpu_mem_mb=900.0, peak_host_ram_mb=1400.0,
    tokens_per_sec=22.0, total_new_tokens=640,
    generations=["quant gen a", "quant gen b"],
)


def test_comparison_table_reports_memory_reduction_direction():
    table = comparison_table_md(_FP16, _NF4)
    assert "Peak GPU memory" in table
    # 900 vs 3100 MB should show up as a negative percent change
    assert "-71%" in table


def test_comparison_table_handles_zero_baseline_without_crashing():
    zero_baseline = RunResult(
        label="fp16/bf16", quantized=False, load_seconds=0.0,
        peak_gpu_mem_mb=0.0, peak_host_ram_mb=0.0,
        tokens_per_sec=0.0, total_new_tokens=0, generations=["", ""],
    )
    table = comparison_table_md(zero_baseline, _NF4)
    assert "n/a" in table


def test_full_report_includes_every_prompt_and_both_generations():
    prompts = ["prompt one", "prompt two"]
    report = full_report_md("Qwen/Qwen2.5-1.5B-Instruct", _FP16, _NF4, prompts)
    for prompt in prompts:
        assert prompt in report
    assert "gen a" in report
    assert "quant gen a" in report


def test_results_json_round_trips_key_fields():
    import json

    payload = json.loads(results_json("some-model", _FP16, _NF4))
    assert payload["model_id"] == "some-model"
    assert payload["fp16"]["tokens_per_sec"] == 28.5
    assert payload["nf4_4bit"]["peak_gpu_mem_mb"] == 900.0
