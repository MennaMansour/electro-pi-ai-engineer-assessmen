# Electro Pi — AI Engineer Technical Test — Submission

Fictional product used across sections for a coherent narrative: **Yalla
Eats**, a food-delivery app. Section 1's voice agent and Section 2's RAG
knowledge base both belong to this same imaginary product.

## Architecture overview

```
┌─────────────────────────────┐   ┌──────────────────────────────────────────┐
│ Section 1 — LiveKit Agent    │   │ Section 2 — RAG Pipeline                  │
│                              │   │                                            │
│ config.py  (models/voice)    │   │ EmbeddingService                          │
│ tools.py   (OrdersBackend)   │   │      │                                    │
│ agent.py   (Agent + tools)   │   │      ▼                                    │
│ session.py (providers, entry)│   │ VectorStoreManager (Qdrant)               │
└─────────────────────────────┘   │      │                                    │
                                   │      ▼                                    │
┌─────────────────────────────┐   │ Retriever (dense + BM25 → RRF fusion)      │
│ Section 3 — Quantization     │   │      │                                    │
│                              │   │      ▼                                    │
│ config.py     (CLI args)     │   │ Reranker (Cohere, or local fallback)      │
│ benchmarking.py (fp16/NF4)   │   │      │                                    │
│ reporting.py  (md/json)      │   │      ▼                                    │
└─────────────────────────────┘   │ Hallucination guard → LLM → citations     │
                                   └──────────────────────────────────────────┘
┌───────────────────────────────────────────────────────────────────────────┐
│ Section 4 — Deployment                                                    │
│ config.py (settings) → backends.py (Dummy / Transformers) → app.py (API) │
│ schemas.py (request/response validation)                                  │
└───────────────────────────────────────────────────────────────────────────┘
```

## Folder structure

```
section1_livekit/
  config.py, tools.py, agent.py, session.py    # Agent / Tools / Session / Config split
  test_agent.py, test_tools.py                 # simulated session + unit tests
  README.md

section2_langchain_rag/
  rag/
    config.py         # pydantic-settings: API keys, Qdrant/Cohere, chunk size, thresholds
    preprocessing.py   # unicode/whitespace cleanup, empty-page dropping
    chunking.py        # RecursiveCharacterTextSplitter + rich metadata
    embedding.py        # EmbeddingService (OpenAI or local TF-IDF)
    vector_store.py    # VectorStoreManager (Qdrant, embedded or Cloud)
    retriever.py        # hybrid dense + BM25 + RRF
    reranker.py          # Cohere Rerank, or local fallback
    prompts.py           # system prompt + citation formatting
    rag_pipeline.py      # RagPipeline orchestrator
  main.py               # CLI entrypoint
  docs/                 # 4 Yalla Eats policy docs (the corpus)
  tests/                # pytest unit tests
  example_qa.md, README.md

section3_quantization/
  config.py, benchmarking.py, reporting.py, quantize_benchmark.py
  test_reporting.py, results_TEMPLATE.md, README.md

section4_deployment/
  config.py, backends.py, schemas.py, app.py
  test_app.py, load_test.py, load_test_output.md, Dockerfile, README.md
```

Each folder has its own `README.md` with setup/run instructions and the
required half-page write-up, so you can run any section independently
within ~10 minutes of cloning.

## Setup

Each section has its own virtualenv + `requirements.txt` (they use
different, sometimes conflicting, dependency sets — e.g. Section 3/4's
`torch`/`bitsandbytes` vs. Section 2's `qdrant-client`). There's no
single shared environment; see each section's README for exact install
commands.

```bash
cd <section_folder>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # or requirements-dummy.txt for Section 4's GPU-free path
```

## Environment variables

| Section | Var | Required? | Purpose |
|---|---|---|---|
| 1 | `OPENAI_API_KEY` | for `test_agent.py` / real LLM | LLM for the agent |
| 1 | `DEEPGRAM_API_KEY`, `CARTESIA_API_KEY`, `LIVEKIT_*` | for the real voice worker only | STT/TTS/room providers — see `.env.example` |
| 2 | `RAG_BACKEND` | no (default `local`) | `local` = offline TF-IDF; `openai` = production |
| 2 | `OPENAI_API_KEY` | if `RAG_BACKEND=openai` | embeddings + generation |
| 2 | `QDRANT_URL`, `QDRANT_API_KEY` | no | omit for embedded in-process Qdrant; set for Qdrant Cloud |
| 2 | `COHERE_API_KEY` | no | omit to use the local fallback reranker |
| 3 | — | no | needs a CUDA GPU, no API keys |
| 4 | `MODEL_BACKEND` | no (default `dummy`) | `dummy` = no GPU needed; `transformers` = real model, GPU required |

## How to run each section

```bash
# 1. LiveKit — simulated tool-calling test (fastest, only needs OPENAI_API_KEY)
cd section1_livekit && python test_agent.py

# 2. RAG — ingest + answer, fully offline
cd section2_langchain_rag && RAG_BACKEND=local python main.py "How long do I have to request a refund?"

# 3. Quantization — needs a CUDA GPU
cd section3_quantization && python quantize_benchmark.py

# 4. Deployment — API + load test, no GPU needed
cd section4_deployment
MODEL_BACKEND=dummy uvicorn app:app --host 0.0.0.0 --port 8000 &
python load_test.py --n 10 --url http://localhost:8000
```

### How to ingest documents (Section 2)

`RagPipeline.ingest()` (called automatically by `main.py`) loads every
file matched by `docs_glob` (default `docs/*.md`), cleans, chunks, embeds,
and upserts into Qdrant, then builds the BM25 sparse index. Re-running
`ingest()` re-indexes (Qdrant upserts fresh point IDs each time).

### How to start the API (Section 4)

```bash
MODEL_BACKEND=dummy uvicorn app:app --host 0.0.0.0 --port 8000
# or via Docker:
docker build -t mini-llm-service . && docker run -p 8000:8000 -e MODEL_BACKEND=dummy mini-llm-service
```

### How to run LiveKit (Section 1)

```bash
python test_agent.py     # offline/simulated, text-only
python session.py dev    # real voice worker, needs LiveKit + Deepgram + OpenAI keys
```

### How to benchmark quantization (Section 3)

```bash
python quantize_benchmark.py --model-id Qwen/Qwen2.5-1.5B-Instruct --max-new-tokens 128
```

## Quick run summary

| Section | Command | Needs |
|---|---|---|
| 1. LiveKit | `cd section1_livekit && python test_agent.py` | `OPENAI_API_KEY` |
| 2. RAG | `cd section2_langchain_rag && RAG_BACKEND=local python main.py "<question>"` | nothing (offline) — or API keys for the full production path |
| 3. Quantization | `cd section3_quantization && python quantize_benchmark.py` | CUDA GPU |
| 4. Deployment | `cd section4_deployment && MODEL_BACKEND=dummy uvicorn app:app` then `python load_test.py` | nothing for the dummy backend — or a CUDA GPU for the real one |

## Tests

Each section has its own pytest suite, runnable without external
services:

```bash
cd section1_livekit && python -m pytest test_tools.py -q            # 4 passed
cd section2_langchain_rag && PYTHONPATH=. python -m pytest tests/ -q # 10 passed
cd section3_quantization && python -m pytest test_reporting.py -q    # 4 passed
cd section4_deployment && MODEL_BACKEND=dummy python -m pytest test_app.py -q  # 5 passed
```

All 23 tests above were actually run while building this submission —
not just written.

## Screenshots

_Placeholder — attach a screenshot of `test_agent.py`'s transcript
output, the RAG `main.py` example run, and the FastAPI `/docs` Swagger
UI here before sending, if a visual walkthrough is useful for the
reviewer._

## Future improvements

- **Section 1**: turn-detector model instead of pure VAD silence
  timeout (see Section 1's write-up); a confirmation turn before
  irreversible tool actions (refunds).
- **Section 2**: `ParentDocumentRetriever` for longer source documents;
  an empirically-tuned `similarity_threshold` from a labeled eval set
  rather than a single hand-picked number; native Qdrant sparse-vector
  hybrid search as an alternative to the BM25+RRF approach used here.
- **Section 3**: GPTQ/AWQ + vLLM comparison alongside bitsandbytes, once
  a GPU is available to run it.
- **Section 4**: swap `transformers.generate` for vLLM/TGI, add request
  queueing + autoscaling + a semantic response cache (see Section 4's
  write-up for the full scaling plan to 50 concurrent users).

## Known limitations

- **No GPU and no network access to Hugging Face Hub, Qdrant Cloud, or
  Cohere's API in the sandbox this was built in** (only PyPI/npm/GitHub
  were reachable). Concretely:
  - **Section 1**: tool-calling logic verified via `test_agent.py`
    (needs only `OPENAI_API_KEY`); the live voice path (`session.py`)
    is written against the current `livekit-agents` API but not
    executed by me.
  - **Section 2**: fully executed end-to-end offline (embedded Qdrant,
    TF-IDF embeddings, BM25+RRF, local reranker fallback) — genuinely
    run, including the hallucination guard correctly refusing an
    out-of-scope question (`example_qa.md`). The Qdrant Cloud and real
    Cohere Rerank code paths are implemented against their real client
    libraries but unexecuted by me; verify with real
    `QDRANT_URL`/`COHERE_API_KEY` on your end.
  - **Section 3**: script is complete, unit-tested (`test_reporting.py`),
    and syntax-checked, but the actual model-loading/generation run
    needs a CUDA GPU I don't have — `results_TEMPLATE.md` has the
    structure to fill in plus my reasoning on the expected direction of
    results.
  - **Section 4**: actually executed end-to-end with the dummy backend
    — server started, `/health`, `/generate`, `/generate/stream`, the
    10-way concurrent `load_test.py`, and 5 `TestClient`-based API tests
    all really ran (`load_test_output.md`). Only the real
    `transformers`/GPU backend is unexecuted by me, for the same
    GPU-access reason as Section 3.
- Where I couldn't execute something myself, I said so explicitly next
  to it rather than presenting assumed or fabricated output as real —
  happy to walk through any section live if useful.
