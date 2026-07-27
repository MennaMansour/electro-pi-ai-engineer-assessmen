"""
VectorStoreManager: the only module that talks to Qdrant directly.

    EmbeddingService -> VectorStoreManager -> Retriever

Nothing outside this file imports `qdrant_client` or `langchain_qdrant`.
That means swapping vector DBs later is a one-file change.

Connection modes (chosen automatically from `RagSettings`):
  - `qdrant_url` set        -> real Qdrant Cloud / self-hosted server
                                (`QdrantClient(url=..., api_key=...)`).
  - `qdrant_url` unset      -> Qdrant's embedded in-process mode
                                (`QdrantClient(location=":memory:")`).
                                Same client API, same collection/query
                                code path, zero network/server -- this is
                                what lets the full hybrid-search +
                                metadata-filter logic actually run and be
                                verified in an offline/sandboxed
                                environment, instead of only being
                                "implemented but never executed".
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import List, Optional

from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from .config import RagSettings
from .embedding import EmbeddingService

logger = logging.getLogger(__name__)


@dataclass
class ScoredChunk:
    """A retrieved chunk plus its similarity score, decoupled from any
    LangChain- or Qdrant-specific result type so downstream code
    (Retriever, Reranker, prompts) has one plain shape to work with.
    """

    document: Document
    score: float


class VectorStoreManager:
    """Owns the Qdrant collection: creation, upsert, dense search, and
    (when supported) native hybrid search. `Retriever` is the only
    consumer of this class.
    """

    def __init__(self, settings: RagSettings, embedding_service: EmbeddingService) -> None:
        self._settings = settings
        self._embedding_service = embedding_service
        self._client = self._build_client(settings)
        self._collection_ready = False

    @staticmethod
    def _build_client(settings: RagSettings) -> QdrantClient:
        if settings.qdrant_url:
            logger.info("Connecting to Qdrant at %s", settings.qdrant_url)
            return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
        logger.info(
            "QDRANT_URL not set -- using embedded in-process Qdrant "
            "(':memory:'). Set QDRANT_URL/QDRANT_API_KEY for Qdrant Cloud."
        )
        return QdrantClient(location=":memory:")

    def _ensure_collection(self, vector_size: int) -> None:
        if self._collection_ready:
            return
        name = self._settings.qdrant_collection_name
        if not self._client.collection_exists(name):
            logger.info(
                "Creating Qdrant collection %r (size=%d, distance=COSINE)",
                name,
                vector_size,
            )
            self._client.create_collection(
                collection_name=name,
                vectors_config=qmodels.VectorParams(
                    size=vector_size, distance=qmodels.Distance.COSINE
                ),
            )
        self._collection_ready = True

    def index_documents(self, documents: List[Document]) -> None:
        """Embeds and upserts every chunk. Metadata (source, page, title,
        chunk_id, token_count -- see chunking.py) is stored as the Qdrant
        payload so it survives round-trip and can be surfaced in
        citations later.
        """
        if not documents:
            logger.warning("index_documents called with an empty document list")
            return

        texts = [d.page_content for d in documents]
        vectors = self._embedding_service.embeddings.embed_documents(texts)
        self._ensure_collection(vector_size=len(vectors[0]))

        points = [
            qmodels.PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={"page_content": doc.page_content, **doc.metadata},
            )
            for doc, vector in zip(documents, vectors)
        ]
        self._client.upsert(
            collection_name=self._settings.qdrant_collection_name, points=points
        )
        logger.info("Upserted %d chunk(s) into Qdrant", len(points))

    def dense_search(self, query: str, k: int) -> List[ScoredChunk]:
        """Cosine-similarity dense search against the query embedding."""
        query_vector = self._embedding_service.embeddings.embed_query(query)
        hits = self._client.query_points(
            collection_name=self._settings.qdrant_collection_name,
            query=query_vector,
            limit=k,
        ).points
        return [self._hit_to_scored_chunk(hit) for hit in hits]

    @staticmethod
    def _hit_to_scored_chunk(hit) -> ScoredChunk:
        payload = dict(hit.payload or {})
        content = payload.pop("page_content", "")
        return ScoredChunk(
            document=Document(page_content=content, metadata=payload),
            score=float(hit.score),
        )

    def all_documents(self) -> List[Document]:
        """Scrolls the full collection -- used by the sparse (BM25) index,
        which needs the raw corpus rather than vectors.
        """
        points, _ = self._client.scroll(
            collection_name=self._settings.qdrant_collection_name,
            limit=10_000,
            with_payload=True,
            with_vectors=False,
        )
        docs = []
        for p in points:
            payload = dict(p.payload or {})
            content = payload.pop("page_content", "")
            docs.append(Document(page_content=content, metadata=payload))
        return docs
