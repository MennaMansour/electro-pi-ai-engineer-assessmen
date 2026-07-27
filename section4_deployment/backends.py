"""
Inference backends: `DummyBackend` (no GPU/model needed -- validates the
serving/streaming/Docker/load-test plumbing anywhere) and
`TransformersBackend` (real Qwen2.5-1.5B-Instruct, 4-bit NF4 via
bitsandbytes, same quantization approach benchmarked in Section 3).

Both implement the same `InferenceBackend` protocol, so `app.py` depends
only on that shape and never branches on which backend is active.
"""

from __future__ import annotations

import asyncio
import logging
from typing import AsyncIterator, Protocol

from config import ServiceSettings

logger = logging.getLogger(__name__)


class InferenceBackend(Protocol):
    async def generate(self, prompt: str, max_new_tokens: int) -> str: ...

    def stream(self, prompt: str, max_new_tokens: int) -> AsyncIterator[str]: ...


class BackendError(RuntimeError):
    """Raised when a backend fails to produce a generation. Caught by the
    API layer's exception handler and turned into a clean 502, rather
    than leaking a raw stack trace to the client.
    """


class DummyBackend:
    """Fake backend with a realistic-shaped latency profile (fixed
    time-to-first-token + per-token delay) so the API/streaming/Docker/
    load-test plumbing can be validated without a GPU or a model
    download.
    """

    def __init__(self, settings: ServiceSettings) -> None:
        self._ttft = settings.dummy_ttft_seconds
        self._per_token = settings.dummy_per_token_seconds
        self._max_tokens_cap = settings.dummy_max_tokens_cap

    async def generate(self, prompt: str, max_new_tokens: int) -> str:
        tokens = [t async for t in self.stream(prompt, max_new_tokens)]
        return " ".join(tokens)

    async def stream(self, prompt: str, max_new_tokens: int) -> AsyncIterator[str]:
        await asyncio.sleep(self._ttft)
        n = min(max_new_tokens, self._max_tokens_cap)
        for i in range(n):
            await asyncio.sleep(self._per_token)
            yield f"tok{i}"


class TransformersBackend:
    """Real backend: transformers + bitsandbytes 4-bit NF4. Loaded once at
    startup (see `app.py`'s lifespan handler), reused across requests.
    """

    def __init__(self, settings: ServiceSettings) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as exc:  # pragma: no cover - environment-dependent
            raise BackendError(
                "transformers/torch/bitsandbytes are required for "
                "MODEL_BACKEND=transformers. Install requirements.txt, or "
                "use MODEL_BACKEND=dummy for a GPU-free smoke test."
            ) from exc

        self._torch = torch
        logger.info("Loading %s (4-bit NF4)...", settings.model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(settings.model_id)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            settings.model_id, quantization_config=bnb_config, device_map="auto"
        )
        self.model.eval()
        logger.info("Model loaded.")

    async def generate(self, prompt: str, max_new_tokens: int) -> str:
        chunks = [c async for c in self.stream(prompt, max_new_tokens)]
        return "".join(chunks)

    async def stream(self, prompt: str, max_new_tokens: int) -> AsyncIterator[str]:
        from threading import Thread

        from transformers import TextIteratorStreamer

        try:
            messages = [{"role": "user", "content": prompt}]
            inputs = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt"
            ).to(self.model.device)

            streamer = TextIteratorStreamer(
                self.tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            gen_kwargs = dict(
                input_ids=inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                streamer=streamer,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            # model.generate blocks, so it must run in a background thread
            # for the streamer to yield tokens incrementally to this async
            # generator instead of only after generation finishes.
            thread = Thread(target=self.model.generate, kwargs=gen_kwargs)
            thread.start()
            for token_text in streamer:
                await asyncio.sleep(0)  # yield control back to the event loop
                yield token_text
            thread.join()
        except Exception as exc:
            logger.exception("Generation failed")
            raise BackendError(f"Generation failed: {exc}") from exc


def build_backend(settings: ServiceSettings) -> InferenceBackend:
    if settings.model_backend == "dummy":
        logger.info("Using DummyBackend (MODEL_BACKEND=dummy)")
        return DummyBackend(settings)
    logger.info("Using TransformersBackend (MODEL_BACKEND=transformers)")
    return TransformersBackend(settings)
