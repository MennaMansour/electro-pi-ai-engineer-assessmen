"""
Centralized configuration for the RAG pipeline.

Everything that used to be a scattered env-var lookup or a magic number
buried in a function now lives here, as a single validated
`pydantic-settings` object. Import `get_settings()` everywhere else in
the package instead of calling `os.getenv` directly.

Env vars (all optional -- sensible local-dev defaults are provided so the
pipeline runs fully offline with `RagSettings()` / `get_settings()` and
no `.env` file at all):

    OPENAI_API_KEY            OpenAI key, required only if EMBEDDING_MODEL /
                               LLM_MODEL point at OpenAI and RAG_BACKEND=openai
    RAG_BACKEND                "openai" | "local" (default: "local")
    QDRANT_URL                 Qdrant Cloud / server URL. If unset, the vector
                               store runs in Qdrant's embedded, in-process
                               ":memory:" mode -- no network, no server, but
                               the exact same client API as production.
    QDRANT_API_KEY             Required alongside QDRANT_URL for Qdrant Cloud.
    QDRANT_COLLECTION_NAME     Collection name (default: "yalla_eats_docs")
    COHERE_API_KEY             Enables the real Cohere Rerank API. If unset,
                               the Reranker falls back to a local heuristic
                               re-scorer (see reranker.py) so the pipeline
                               still runs end-to-end without the key.
    CHUNK_SIZE / CHUNK_OVERLAP Text-splitter parameters.
    SIMILARITY_THRESHOLD       Minimum fused/reranked score to trust a result.
    TOP_K                      How many chunks to retrieve before reranking.
    RERANK_TOP_N               How many chunks to keep after reranking.
    EMBEDDING_MODEL / LLM_MODEL Model identifiers for the "openai" backend.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RagSettings(BaseSettings):
    """All tunables for the RAG pipeline, loaded from env / `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # -- Backend selection ------------------------------------------------
    rag_backend: Literal["openai", "local"] = Field(
        default="local",
        description=(
            "'openai' uses real OpenAIEmbeddings + ChatOpenAI. 'local' uses "
            "a dependency-free TF-IDF embedding + template answerer, so the "
            "chunking/retrieval/hybrid-fusion/rerank/guardrail logic can be "
            "exercised with zero API keys and no network access."
        ),
    )

    # -- API keys -----------------------------------------------------------
    openai_api_key: Optional[str] = None
    cohere_api_key: Optional[str] = Field(
        default=None,
        description="If unset, Reranker uses a local fallback scorer instead "
        "of the Cohere Rerank API.",
    )

    # -- Qdrant ---------------------------------------------------------------
    qdrant_url: Optional[str] = Field(
        default=None,
        description="If unset, Qdrant runs embedded in-process (':memory:').",
    )
    qdrant_api_key: Optional[str] = None
    qdrant_collection_name: str = "yalla_eats_docs"

    # -- Chunking -------------------------------------------------------------
    chunk_size: int = Field(
        default=700,
        description="RecursiveCharacterTextSplitter chunk size, in characters. "
        "700 balances enough context per chunk to be self-contained against "
        "small enough that irrelevant surrounding text doesn't dilute "
        "embedding similarity -- our source docs are short policy pages, so "
        "700 chars (~150-180 tokens) usually covers one full policy point.",
    )
    chunk_overlap: int = Field(
        default=150,
        description="150 (~20% of chunk_size) preserves sentences that "
        "straddle a chunk boundary without excessive duplication across "
        "the index.",
    )

    # -- Retrieval / rerank ----------------------------------------------------
    top_k: int = Field(default=8, description="Candidates pulled before rerank.")
    rerank_top_n: int = Field(default=5, description="Chunks kept after rerank.")
    similarity_threshold: float = Field(
        default=0.35,
        description="Minimum fused hybrid-retrieval score (0-1 range after "
        "normalization) to treat a result as relevant context. Below this, "
        "the hallucination guard refuses to answer instead of forwarding "
        "weak context to the LLM.",
    )

    # -- Models -----------------------------------------------------------------
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o-mini"

    # -- Docs -------------------------------------------------------------------
    docs_glob: str = "docs/*.md"


@lru_cache(maxsize=1)
def get_settings() -> RagSettings:
    """Process-wide cached settings singleton."""
    return RagSettings()
