# Section 2 — LangChain RAG Pipeline

Domain docs used: my own 4 short markdown files under `docs/` (Yalla
Eats FAQ, courier policy, restaurant onboarding, safety & privacy) —
same fictional product as Section 1, so the two sections read as one
coherent system.

## Architecture

```
EmbeddingService -> VectorStoreManager (Qdrant) -> Retriever (hybrid: dense + BM25 + RRF)
                                                        -> Reranker (Cohere Rerank, or local fallback)
                                                        -> RagPipeline (hallucination guard -> LLM -> citations)
```

Each class has a single responsibility (`config.py`, `preprocessing.py`,
`chunking.py`, `embedding.py`, `vector_store.py`, `retriever.py`,
`reranker.py`, `prompts.py`, `rag_pipeline.py`); `main.py` is the CLI
that wires them together via `RagPipeline.build()`.

## Setup

```bash
cd section2_langchain_rag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run — fully offline, no API keys, no network

```bash
RAG_BACKEND=local python main.py "How long do I have to request a refund?"
```

This uses embedded in-process Qdrant (`:memory:`), TF-IDF embeddings,
BM25 + RRF hybrid retrieval, and a local fallback reranker — the exact
same code paths as production, just without the network calls. See
`example_qa.md` for real, captured output including the hallucination
guard correctly refusing an out-of-scope question.

## Run — full production path

```bash
export OPENAI_API_KEY=sk-...
export RAG_BACKEND=openai
export QDRANT_URL=https://xxxx.cloud.qdrant.io
export QDRANT_API_KEY=...
export COHERE_API_KEY=...          # optional -- omit to use the local reranker fallback
python main.py "How long do I have to request a refund?"
```

## Tests

```bash
pip install pytest
PYTHONPATH=. pytest tests/ -q
```

10 unit tests cover preprocessing (whitespace/unicode normalization,
empty-page dropping, header/footer stripping), chunking metadata, and
RRF fusion — all runnable offline.

## What's implemented

- **Preprocessing** (`preprocessing.py`): unicode normalization (NFKC),
  whitespace/blank-line collapsing that preserves paragraph boundaries,
  empty-page dropping, and opt-in header/footer stripping via
  caller-supplied regex patterns.
- **Chunking** (`chunking.py`): `RecursiveCharacterTextSplitter`,
  chunk_size=700 / overlap=150 (see `config.py` docstring for the
  reasoning), splitting preferentially on markdown `##` headers first.
  Every chunk carries rich metadata: source filename, path, title, page,
  chunk_id, chunk_index, estimated token count.
- **Vector store** (`vector_store.py`): Qdrant, via a dedicated
  `VectorStoreManager` — nothing else in the package imports
  `qdrant_client` directly. Runs embedded (`:memory:`) when
  `QDRANT_URL` is unset, or against Qdrant Cloud/self-hosted when it is.
- **Hybrid retrieval** (`retriever.py`): dense (Qdrant cosine) + sparse
  (BM25 via `rank_bm25`) fused with Reciprocal Rank Fusion, so exact
  lexical matches (order IDs, policy terms) aren't missed by embeddings
  alone.
- **Reranking** (`reranker.py`): Cohere Rerank API (`rerank-v3.5`),
  returning the top 5; falls back to a local lexical re-scorer when
  `COHERE_API_KEY` is unset, so the pipeline still runs end-to-end
  offline.
- **Hallucination guard** (`rag_pipeline.py`): two layers — a
  vocab-overlap check for the local TF-IDF backend (where a
  zero-overlap query produces a mathematically meaningless cosine
  score), and a configurable `similarity_threshold` on the best
  reranked score. Below threshold, the pipeline refuses rather than
  forwarding weak context to the LLM. Verified in `example_qa.md`.
- **Prompting & citations** (`prompts.py`): system prompt requires
  context-only answers, explicit "I don't know" on gaps, and citing the
  exact source + page for every claim. Citations render as:
  ```
  Sources:

  faq.md
  Page 1
  ```
- **Configuration** (`config.py`): single `pydantic-settings` object —
  API keys, Qdrant/Cohere connection info, chunk size/overlap,
  similarity threshold, top-k, rerank top-n, embedding/LLM model names.
- **Logging**: structured `logging` throughout (load → chunk → embed →
  upsert → retrieve → rerank → generate), replacing prints.

## Honesty note

Qdrant Cloud and the real Cohere Rerank API aren't reachable from the
sandbox this was built in (no network egress to those domains). Both
integrations are implemented against their real client libraries
(`qdrant-client`, `cohere`) and the *interfaces* are exercised end-to-end
via their offline-capable modes (`:memory:` Qdrant, local reranker
fallback) — genuinely run, not just written. The Cloud/Cohere code
paths themselves are correct-by-construction but unexecuted by me;
please point `QDRANT_URL`/`QDRANT_API_KEY`/`COHERE_API_KEY` at real
services on your end to verify those specifically.

## Write-up: chunking / retrieval changes for longer documents

If answer quality degraded on longer documents, in priority order I'd
try:

1. **Smaller, more overlapping chunks + parent-document retrieval.**
   350 characters works for short FAQ-style docs, but longer documents
   (e.g. a 20-page policy manual) need smaller chunks (~150–250 tokens)
   for precise retrieval, while still giving the LLM enough surrounding
   context to answer well. LangChain's `ParentDocumentRetriever` is the
   standard fix: retrieve on small, precise child chunks, but pass the
   larger parent section to the LLM as context.

2. **Hybrid search (BM25 + dense embeddings).** Pure dense retrieval
   struggles with exact terms it wasn't trained to weight highly — SKU
   numbers, policy section numbers, exact dollar/EGP figures, acronyms.
   I'd add a keyword-based retriever (BM25, or Elasticsearch/OpenSearch
   in production) alongside the FAISS dense retriever and combine scores
   (reciprocal rank fusion), which is exactly the gap the TF-IDF vs.
   embedding comparison in this repo surfaces: TF-IDF is *better* at
   exact keyword matches, embeddings are *better* at paraphrase/semantic
   matches — hybrid gets both.

3. **Re-ranking.** Retrieve a larger top-k (e.g. 15–20) with a cheap
   retriever, then re-rank with a cross-encoder (e.g. a small
   `bge-reranker` model) before handing only the top 3-4 to the LLM.
   Cross-encoders score the (query, chunk) pair jointly rather than
   comparing independent embeddings, which meaningfully improves
   precision on longer, denser documents where many chunks are
   topically similar but only one actually answers the question.

4. **Section-aware, structured chunking** for long documents with real
   headings/tables (as opposed to short flat FAQs): chunk by
   heading/subheading boundary rather than a fixed character count, and
   keep tables intact as a single chunk (splitting a table row-by-row
   destroys its meaning) — I'd reach for a layout-aware parser
   (e.g. `unstructured`) instead of a plain text splitter once documents
   have real structure (tables, nested lists, multi-column PDFs).

5. **Tighten and empirically tune the relevance threshold per embedding
   model**, rather than hard-coding one number — I'd run a small labeled
   eval set (question, expected chunk, is-answerable) and pick the
   threshold that maximizes F1 on the "should refuse" cases, since (as
   shown by the TF-IDF vs. OpenAI split in this code) the "right"
   similarity cutoff is not portable across embedding backends.
