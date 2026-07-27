"""
Section 4 - Model Deployment: FastAPI serving layer
=====================================================

Wraps an LLM behind a REST API with:
  - POST /generate         non-streaming completion
  - POST /generate/stream  token-by-token streaming (Server-Sent Events)
  - GET  /health           liveness/readiness probe

Backend is chosen via MODEL_BACKEND env var (see config.py):
  MODEL_BACKEND=dummy        -> no GPU/model download required; lets the
                                Docker build, streaming endpoint, and
                                load_test.py be exercised end-to-end
                                anywhere (including the sandbox this was
                                authored in) to validate the *serving*
                                architecture independent of model
                                availability.
  MODEL_BACKEND=transformers -> real Qwen2.5-1.5B-Instruct, 4-bit NF4 via
                                bitsandbytes (same quantization as
                                Section 3). Requires a CUDA GPU.

Why FastAPI + raw transformers instead of vLLM/TGI for this task: at
the single-request / take-home-test scale, FastAPI + transformers is
the fastest thing to get correct, containerized, and demonstrably
streaming with full control over the code. It is NOT what I'd choose
past a handful of concurrent users -- see the README write-up for what
I'd swap in (vLLM/TGI) once real concurrency/batching matters.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from backends import BackendError, InferenceBackend, build_backend
from config import ServiceSettings, get_settings
from schemas import ErrorResponse, GenerateRequest, GenerateResponse, HealthResponse

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s"
)
logger = logging.getLogger("inference-service")

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info("Starting up with MODEL_BACKEND=%s", settings.model_backend)
    _state["settings"] = settings
    _state["backend"] = build_backend(settings)
    yield
    logger.info("Shutting down")
    _state.clear()


app = FastAPI(title="Mini LLM Inference Service", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Dependency injection: routes depend on these functions rather than
# reaching into a global dict directly, so they're swappable in tests.
# ---------------------------------------------------------------------------
def get_backend() -> InferenceBackend:
    return _state["backend"]


def get_current_settings() -> ServiceSettings:
    return _state["settings"]


# ---------------------------------------------------------------------------
# Exception handling: BackendError (a generation failure) becomes a clean
# 502 with a structured body instead of a raw traceback reaching the
# client.
# ---------------------------------------------------------------------------
@app.exception_handler(BackendError)
async def handle_backend_error(request: Request, exc: BackendError) -> JSONResponse:
    logger.error("Backend error on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=502,
        content=ErrorResponse(error="backend_error", detail=str(exc)).model_dump(),
    )


@app.get("/health", response_model=HealthResponse)
async def health(settings: ServiceSettings = Depends(get_current_settings)) -> HealthResponse:
    return HealthResponse(status="ok", backend=settings.model_backend, model=settings.model_id)


@app.post("/generate", response_model=GenerateResponse)
async def generate(
    req: GenerateRequest,
    backend: InferenceBackend = Depends(get_backend),
    settings: ServiceSettings = Depends(get_current_settings),
) -> GenerateResponse:
    t0 = time.time()
    text = await backend.generate(req.prompt, req.max_new_tokens)
    return GenerateResponse(
        text=text, latency_seconds=time.time() - t0, backend=settings.model_backend
    )


@app.post("/generate/stream")
async def generate_stream(
    req: GenerateRequest, backend: InferenceBackend = Depends(get_backend)
) -> StreamingResponse:
    async def event_source() -> AsyncGenerator[bytes, None]:
        try:
            async for token in backend.stream(req.prompt, req.max_new_tokens):
                yield f"data: {token}\n\n".encode("utf-8")
        except BackendError as exc:
            logger.error("Streaming generation failed: %s", exc)
            yield f"data: [ERROR] {exc}\n\n".encode("utf-8")
        finally:
            yield b"data: [DONE]\n\n"

    return StreamingResponse(event_source(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
