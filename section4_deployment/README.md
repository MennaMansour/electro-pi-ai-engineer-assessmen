# Section 4 — Model Deployment

## Setup

```bash
cd section4_deployment
python -m venv .venv && source .venv/bin/activate

# fast, no-GPU smoke test of the API/streaming/Docker path:
pip install -r requirements-dummy.txt

# OR the real GPU-backed model (needs a CUDA GPU):
pip install -r requirements.txt
```

## Run — locally

```bash
# dummy backend (no GPU/model needed, exercises the full API/streaming path):
MODEL_BACKEND=dummy uvicorn app:app --host 0.0.0.0 --port 8000

# real model (GPU required):
MODEL_BACKEND=transformers uvicorn app:app --host 0.0.0.0 --port 8000
```

Try it:
```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "Explain REST APIs simply.", "max_new_tokens": 64}'
curl -N -X POST http://localhost:8000/generate/stream \
  -H 'Content-Type: application/json' \
  -d '{"prompt": "Explain REST APIs simply.", "max_new_tokens": 64}'
```

## Run — Docker

```bash
docker build -t mini-llm-service .

# CPU-only smoke test (dummy backend, works on any machine):
docker run -p 8000:8000 -e MODEL_BACKEND=dummy mini-llm-service

# Real GPU inference:
docker run --gpus all -p 8000:8000 -e MODEL_BACKEND=transformers mini-llm-service
```

## Run — load test

```bash
python load_test.py --n 10 --url http://localhost:8000
```

**Actually run and verified** (dummy backend, n=10 concurrent) — see
`load_test_output.md` for the full captured output, including the
`/health` and `/generate/stream` manual checks. Summary:

```
Time-to-first-token: n=10  min=0.176s  p50=0.218s  p95=0.220s  max=0.220s  mean=0.214s
Total latency:       n=10  min=0.996s  p50=1.001s  p95=1.004s  max=1.004s  mean=1.001s
```

I could not run this against the real `transformers`/GPU backend in
the sandbox this was built in (no GPU, no Hugging Face Hub network
access) — run it yourself with `MODEL_BACKEND=transformers` on your
GPU and compare against the dummy-backend numbers above; see
`load_test_output.md` for what to expect to change (and why).

## Tests

```bash
pip install pytest
MODEL_BACKEND=dummy pytest test_app.py -q
```

5 API-level tests using FastAPI's `TestClient` against the real app
(dependency-injected dummy backend) — health, generation, request
validation (empty prompt / over-ceiling `max_new_tokens` both correctly
rejected with 422), and the streaming `[DONE]` sentinel. All passing.

## What's implemented

- **Architecture**: `config.py` (`pydantic-settings` `ServiceSettings`
  — model backend, model id, dummy-backend tuning, token ceilings),
  `backends.py` (`DummyBackend` / `TransformersBackend`, both
  implementing the same `InferenceBackend` protocol so `app.py` never
  branches on which is active), `schemas.py` (request/response Pydantic
  models with real validation: `prompt` non-empty, `max_new_tokens`
  bounded 1–512), `app.py` (routes only — backend/settings are
  dependency-injected via `Depends`, not read from a global).
- **Exception handling**: a `BackendError` exception handler turns
  generation failures into a clean structured 502 instead of a raw
  traceback reaching the client; the streaming endpoint surfaces the
  same error as an SSE event before closing.
- **API**: FastAPI, chosen over a bare inference-server (vLLM/TGI) for
  this task because it's the fastest path to a *fully controlled,
  correct, containerized, streaming* implementation without standing up
  an extra service — at take-home-test scale that's the right
  trade-off. See the write-up below for exactly when I'd swap to
  vLLM/TGI instead.
- **Streaming**: `/generate/stream` uses `transformers.TextIteratorStreamer`
  run on a background thread (since `model.generate` is blocking) and
  re-exposes it as an async generator over Server-Sent Events. Verified
  working with the dummy backend (`load_test_output.md`).
- **Containerization**: single `Dockerfile`, CUDA runtime base image so
  the same image runs the real GPU backend (`--gpus all`) or the dummy
  backend (no GPU) purely via the `MODEL_BACKEND` env var — one image,
  two ways to validate it.
- **Load/latency test**: `load_test.py` fires N concurrent requests,
  reports TTFT (via the streaming endpoint) and total latency (via the
  non-streaming endpoint) with min/p50/p95/max/mean.

## Write-up: scaling to 50 concurrent production users

The current design (one FastAPI process, `transformers.generate` called
directly, one request fully occupying the model's forward pass at a
time) would fall over well before 50 concurrent users — every request
serializes on the GPU with no batching, so latency would grow roughly
linearly with concurrent load. To actually serve 50 concurrent users
I'd change:

1. **Swap the inference engine for vLLM (or TGI).** This is the single
   highest-leverage change. vLLM adds continuous batching (new requests
   join an in-flight batch instead of queuing behind it) and
   PagedAttention (efficient KV-cache memory management), which is the
   difference between "1 GPU serves ~1-2 users well" and "1 GPU serves
   dozens" for a small model like this. I'd keep the same FastAPI
   surface (`/generate`, `/generate/stream`) as a thin proxy in front of
   vLLM's OpenAI-compatible server, so nothing about the public API
   contract changes.
2. **Request queueing + backpressure.** Even with batching, there's a
   ceiling. I'd add an explicit queue (e.g. a bounded `asyncio.Queue` or
   a proper broker like Redis/RQ for multi-instance deployments) so
   request 51 gets a fast, honest 429/503 + retry-after instead of
   silently degrading everyone's latency — and expose queue depth as a
   metric to drive autoscaling.
3. **Horizontal autoscaling behind a load balancer.** Multiple GPU
   replicas (each running its own vLLM instance) behind a load
   balancer, scaled on a combination of GPU utilization and queue depth
   rather than just request count, since latency is much more sensitive
   to "how full is the batch" than "how many HTTP connections are open."
4. **Caching.** For workloads with repeated/near-duplicate prompts
   (e.g. the same FAQ-style questions from Section 2), a semantic
   response cache in front of generation avoids re-running the model
   entirely for a meaningful fraction of traffic — high value, low
   effort relative to the infra changes above.
5. **Separate the streaming vs. batch API paths operationally.**
   Streaming holds a connection open for the full generation; at 50
   concurrent users I'd put streaming connections behind a different
   timeout/connection-limit policy (and possibly a different worker
   pool) than short-lived batch `/generate` calls, so one slow stream
   doesn't starve connection slots for everyone else.
6. **Observability**: per-request TTFT/total-latency/queue-time metrics
   (Prometheus) plus GPU utilization/memory, so I can tell *which* of
   the above levers (batching, replicas, cache) is actually the
   bottleneck under real traffic instead of guessing.

In short: the FastAPI layer stays the stable public contract; almost
everything below it (single-process `transformers.generate` →
vLLM + queueing + autoscaled replicas + caching) changes once real
concurrency is a requirement rather than a nice-to-have.
