"""
EmbeddingService: the only place that knows how to turn text into vectors.

`VectorStoreManager` depends on this, never on a concrete embeddings
class directly -- swapping embedding providers means changing this
factory function, nothing downstream.
"""

from __future__ import annotations

import logging
from typing import List

from langchain_core.embeddings import Embeddings

from .config import RagSettings

logger = logging.getLogger(__name__)


class TfidfEmbeddings(Embeddings):
    """Dependency-free TF-IDF embedding used for the offline/local backend.

    NOT semantically meaningful the way a real dense embedding is -- it's
    a stand-in so the rest of the pipeline (chunking, hybrid retrieval,
    rerank, guardrail, citations) can run and be tested with zero API
    keys / no network access. Swap for OpenAIEmbeddings (or a local
    sentence-transformers model) for real deployments.
    """

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._fitted = False

    def has_vocab_overlap(self, text: str) -> bool:
        """True if `text` shares vocabulary with the fitted corpus -- used to
        catch fully out-of-domain queries where the TF-IDF vector would
        otherwise be all-zero (cosine similarity is undefined there).
        """
        if not self._fitted:
            return False
        raw = self._vectorizer.transform([text]).toarray()[0]
        return bool(raw.any())

    def _fit_if_needed(self, texts: List[str]) -> None:
        if not self._fitted:
            self._vectorizer.fit(texts)
            self._fitted = True

    @staticmethod
    def _l2_normalize(vecs) -> List[List[float]]:
        import numpy as np

        arr = np.asarray(vecs, dtype=float)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (arr / norms).tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        self._fit_if_needed(texts)
        return self._l2_normalize(self._vectorizer.transform(texts).toarray())

    def embed_query(self, text: str) -> List[float]:
        return self._l2_normalize(self._vectorizer.transform([text]).toarray())[0]


class EmbeddingService:
    """Factory + thin wrapper around whichever `Embeddings` implementation
    the configured backend needs. Everything else in the package talks to
    `EmbeddingService`, never to `OpenAIEmbeddings` / `TfidfEmbeddings`
    directly.
    """

    def __init__(self, settings: RagSettings) -> None:
        self._settings = settings
        self._embeddings: Embeddings = self._build(settings)

    @staticmethod
    def _build(settings: RagSettings) -> Embeddings:
        if settings.rag_backend == "openai":
            from langchain_openai import OpenAIEmbeddings

            logger.info("Using OpenAIEmbeddings(model=%s)", settings.embedding_model)
            return OpenAIEmbeddings(
                model=settings.embedding_model, api_key=settings.openai_api_key
            )

        logger.info("Using local TF-IDF embeddings (RAG_BACKEND=local)")
        return TfidfEmbeddings()

    @property
    def embeddings(self) -> Embeddings:
        return self._embeddings

    @property
    def vector_size(self) -> int:
        """Embedding dimensionality, needed up front to create the Qdrant
        collection. OpenAI's `text-embedding-3-small` is fixed at 1536; the
        local TF-IDF backend's dimensionality depends on the fitted
        vocabulary, so it's only known after the first `embed_documents`
        call (`VectorStoreManager` handles that ordering).
        """
        if self._settings.rag_backend == "openai":
            return 1536
        vec = getattr(self._embeddings, "_vectorizer", None)
        if vec is not None and hasattr(vec, "vocabulary_"):
            return len(vec.vocabulary_)
        raise RuntimeError(
            "Local embeddings must be fit (via embed_documents) before "
            "vector_size is known."
        )
