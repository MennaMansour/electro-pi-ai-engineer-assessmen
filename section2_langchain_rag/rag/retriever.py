"""
Retriever: hybrid (dense + sparse) retrieval with Reciprocal Rank Fusion.

We use Dense (Qdrant cosine) + BM25 (`rank_bm25`) + RRF rather than
Qdrant's native server-side hybrid search, because RRF-over-two-independent-
rankers works identically whether Qdrant is running embedded
(":memory:", used for local/offline testing here) or as a real Cloud
cluster -- it needs nothing beyond the plain vector search and a raw
corpus scan this project already has, so the exact same retrieval
quality is verified in both environments. Native Qdrant hybrid search
(sparse vectors + `query_points(..., using=...)` fusion) is a drop-in
alternative once a single deployment target is fixed -- see README.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from rank_bm25 import BM25Okapi

from .config import RagSettings
from .vector_store import ScoredChunk, VectorStoreManager

logger = logging.getLogger(__name__)

_RRF_K = 60  # standard RRF smoothing constant


class Retriever:
    """Combines dense vector search with BM25 sparse search via Reciprocal
    Rank Fusion, so lexical matches (exact order IDs, policy terms) aren't
    missed by embeddings alone, and semantic matches aren't missed by BM25
    alone.
    """

    def __init__(self, settings: RagSettings, vector_store: VectorStoreManager) -> None:
        self._settings = settings
        self._vector_store = vector_store
        self._bm25: BM25Okapi | None = None
        self._bm25_corpus: List = []

    def build_sparse_index(self) -> None:
        """(Re)builds the BM25 index from whatever is currently in Qdrant.
        Called once after `index_documents`, since BM25 needs the raw
        corpus rather than embeddings.
        """
        self._bm25_corpus = self._vector_store.all_documents()
        tokenized = [self._tokenize(d.page_content) for d in self._bm25_corpus]
        if not tokenized:
            logger.warning("build_sparse_index called on an empty corpus")
            self._bm25 = None
            return
        self._bm25 = BM25Okapi(tokenized)
        logger.info("Built BM25 sparse index over %d chunk(s)", len(tokenized))

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return text.lower().split()

    def _sparse_search(self, query: str, k: int) -> List[ScoredChunk]:
        if self._bm25 is None or not self._bm25_corpus:
            return []
        scores = self._bm25.get_scores(self._tokenize(query))
        ranked = sorted(
            zip(self._bm25_corpus, scores), key=lambda x: x[1], reverse=True
        )[:k]
        return [ScoredChunk(document=doc, score=float(s)) for doc, s in ranked]

    def retrieve(self, query: str, k: Optional[int] = None) -> List[ScoredChunk]:
        """Runs dense + sparse search and fuses the two rankings with RRF.

        RRF score for a document = sum over each ranker it appears in of
        1 / (_RRF_K + rank). This rewards documents that rank well in
        *either* signal without needing the two raw score scales
        (cosine similarity vs. BM25) to be normalized against each other.
        """
        k = k or self._settings.top_k
        dense_hits = self._vector_store.dense_search(query, k=k)
        sparse_hits = self._sparse_search(query, k=k)

        rrf_scores: Dict[str, float] = {}
        doc_by_key: Dict[str, ScoredChunk] = {}

        for ranked_list in (dense_hits, sparse_hits):
            for rank, hit in enumerate(ranked_list):
                key = hit.document.metadata.get("chunk_id") or hit.document.page_content
                rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (_RRF_K + rank + 1)
                doc_by_key[key] = hit

        fused = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:k]

        # RRF's raw scale (roughly 0 to ~2/_RRF_K) isn't a 0-1 similarity,
        # so we min-max normalize it against this query's own results --
        # this keeps `similarity_threshold` in config.py meaningful and
        # comparable across queries regardless of how many rankers a hit
        # appeared in.
        if not fused:
            return []
        max_score = fused[0][1]
        return [
            ScoredChunk(
                document=doc_by_key[key].document,
                score=(score / max_score) if max_score > 0 else 0.0,
            )
            for key, score in fused
        ]

