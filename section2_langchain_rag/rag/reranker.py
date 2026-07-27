"""
Reranker: reorders retrieval candidates using the Cohere Rerank API,
falling back to a local lexical re-scorer when no `COHERE_API_KEY` is
configured (so the pipeline still runs end-to-end offline, consistent
with the rest of this package -- see README "Honesty" section).
"""

from __future__ import annotations

import logging
from typing import List

from .config import RagSettings
from .vector_store import ScoredChunk

logger = logging.getLogger(__name__)


class Reranker:
    """Takes the top-`top_k` fused hybrid-retrieval candidates and returns
    the best `rerank_top_n`, re-scored by a cross-encoder-style reranker.
    """

    def __init__(self, settings: RagSettings) -> None:
        self._settings = settings
        self._client = None
        if settings.cohere_api_key:
            import cohere

            self._client = cohere.Client(settings.cohere_api_key)
            logger.info("Reranker: using Cohere Rerank API (model=rerank-v3.5)")
        else:
            logger.info(
                "Reranker: COHERE_API_KEY not set -- using local fallback "
                "reranker (lexical overlap re-scoring)"
            )

    def rerank(self, query: str, candidates: List[ScoredChunk]) -> List[ScoredChunk]:
        if not candidates:
            return []
        top_n = self._settings.rerank_top_n
        if self._client is not None:
            return self._rerank_cohere(query, candidates, top_n)
        return self._rerank_local(query, candidates, top_n)

    def _rerank_cohere(
        self, query: str, candidates: List[ScoredChunk], top_n: int
    ) -> List[ScoredChunk]:
        docs = [c.document.page_content for c in candidates]
        response = self._client.rerank(
            model="rerank-v3.5", query=query, documents=docs, top_n=top_n
        )
        return [
            ScoredChunk(
                document=candidates[result.index].document,
                score=float(result.relevance_score),
            )
            for result in response.results
        ]

    @staticmethod
    def _rerank_local(
        query: str, candidates: List[ScoredChunk], top_n: int
    ) -> List[ScoredChunk]:
        """Offline stand-in for Cohere Rerank: re-scores each candidate by
        query-term overlap ratio, blended with its incoming retrieval
        score. Not a substitute for a real cross-encoder's semantic
        judgment -- only meant to exercise the rerank -> top-N -> guardrail
        code path without a live API key.
        """
        query_terms = set(query.lower().split())

        def overlap_score(chunk: ScoredChunk) -> float:
            doc_terms = set(chunk.document.page_content.lower().split())
            if not query_terms:
                return chunk.score
            overlap = len(query_terms & doc_terms) / len(query_terms)
            return 0.5 * overlap + 0.5 * chunk.score

        rescored = sorted(candidates, key=overlap_score, reverse=True)[:top_n]
        return [
            ScoredChunk(document=c.document, score=overlap_score(c)) for c in rescored
        ]
