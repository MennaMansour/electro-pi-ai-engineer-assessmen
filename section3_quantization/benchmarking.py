"""
Core benchmarking logic: load a model (fp16/bf16 or 4-bit NF4), run it
over a fixed prompt set, and measure memory + throughput.

Split out from the CLI (`quantize_benchmark.py`) and reporting
(`reporting.py`) so each has a single responsibility and this module can
be unit tested (the pure helpers, at least) without a GPU.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import List

logger = logging.getLogger(__name__)


class NoAcceleratorError(RuntimeError):
    """Raised when no CUDA GPU is available.

    Deliberately a clear, typed error instead of letting the run fail
    deep inside `bitsandbytes`/`transformers` with a confusing traceback
    -- 4-bit bitsandbytes quantization requires a CUDA GPU.
    """


@dataclass
class RunResult:
    label: str
    quantized: bool
    load_seconds: float
    peak_gpu_mem_mb: float
    peak_host_ram_mb: float
    tokens_per_sec: float
    total_new_tokens: int
    generations: List[str] = field(default_factory=list)


def _peak_gpu_mem_mb() -> float:
    import torch

    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024**2)


def _peak_host_ram_mb() -> float:
    """Resident set size of the current process, in MB. Reported alongside
    GPU memory since quantization also changes how much lives in host RAM
    (e.g. during model loading/offload), not only VRAM.
    """
    try:
        import resource

        # ru_maxrss is KB on Linux, bytes on macOS -- assume Linux (the
        # target deployment environment for this project).
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except ImportError:
        import psutil

        return psutil.Process().memory_info().rss / (1024**2)


def require_cuda() -> None:
    import torch

    if not torch.cuda.is_available():
        raise NoAcceleratorError(
            "No CUDA GPU detected. This benchmark (particularly the 4-bit "
            "bitsandbytes path) requires a CUDA GPU -- run on a machine/"
            "Colab instance with one, e.g. a free-tier T4/L4."
        )


def load_model(model_id: str, quantized: bool):
    """Loads the tokenizer + model, either at bf16 or NF4 4-bit.

    Returns (tokenizer, model, load_seconds).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    t0 = time.time()
    if quantized:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb_config, device_map="auto"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto"
        )
    load_seconds = time.time() - t0
    model.eval()
    logger.info("Loaded %s (quantized=%s) in %.1fs", model_id, quantized, load_seconds)
    return tokenizer, model, load_seconds


def run_benchmark(
    model_id: str,
    label: str,
    quantized: bool,
    prompts: List[str],
    max_new_tokens: int,
) -> RunResult:
    """Loads the model once, runs every prompt through greedy decoding, and
    returns timing/memory/quality data for the whole run.
    """
    import torch

    require_cuda()
    tokenizer, model, load_seconds = load_model(model_id, quantized)

    generations: List[str] = []
    total_new_tokens = 0
    total_gen_time = 0.0

    with torch.inference_mode():
        for prompt in prompts:
            messages = [{"role": "user", "content": prompt}]
            inputs = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt"
            ).to(model.device)

            t0 = time.time()
            output = model.generate(
                inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # greedy: deterministic, fair speed comparison
                pad_token_id=tokenizer.eos_token_id,
            )
            gen_time = time.time() - t0

            new_tokens = output.shape[1] - inputs.shape[1]
            total_new_tokens += new_tokens
            total_gen_time += gen_time

            text = tokenizer.decode(output[0][inputs.shape[1] :], skip_special_tokens=True)
            generations.append(text)
            logger.info("Generated %d tokens in %.2fs for prompt: %.40r", new_tokens, gen_time, prompt)

    tokens_per_sec = total_new_tokens / total_gen_time if total_gen_time > 0 else 0.0
    result = RunResult(
        label=label,
        quantized=quantized,
        load_seconds=load_seconds,
        peak_gpu_mem_mb=_peak_gpu_mem_mb(),
        peak_host_ram_mb=_peak_host_ram_mb(),
        tokens_per_sec=tokens_per_sec,
        total_new_tokens=total_new_tokens,
        generations=generations,
    )

    del model
    torch.cuda.empty_cache()
    return result
