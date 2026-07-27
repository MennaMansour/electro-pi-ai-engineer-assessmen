"""
RagPipeline: orchestrates the full flow --

    load & clean docs -> chunk -> embed -> index into Qdrant
                                                |
    question -> hybrid retrieve -> rerank -> hallucination guard -> LLM
                                                                       |
                                                                answer + citations

Every step delegates to its own single-responsibility class
(EmbeddingService, VectorStoreManager, Retriever, Reranker); this class
only sequences them and owns nothing vendor-specific itself.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from langchain_core.output_parsers import StrOutputParser

from .chunking import chunk_documents, load_documents
from .config import RagSettings, get_settings
from .embedding import EmbeddingService, TfidfEmbeddings
from .prompts import NO_CONTEXT_ANSWER, QA_PROMPT, format_context_block
from .reranker import Reranker
from .retriever import Retriever
from .vector_store import ScoredChunk, VectorStoreManager

logger = logging.getLogger(__name__)


@dataclass
class Citation:
    source: str
    title: str
    page: int
    chunk_id: str


@dataclass
class RagAnswer:
    question: str
    answer: str
    citations: List[Citation] = field(default_factory=list)
    found_context: bool = True

    def format_sources(self) -> str:
        """Renders citations in the required format:

            Sources:

            Employee_Handbook.pdf
            Page 6
        """
        if not self.citations:
            return "Sources: (none - out of scope)"
        seen = set()
        lines = ["Sources:"]
        for c in self.citations:
            key = (c.source, c.page)
            if key in seen:
                continue
            seen.add(key)
            lines.append(f"\n{c.source}\nPage {c.page}")
        return "\n".join(lines)


class RagPipeline:
    """Top-level façade used by `main.py` / the API layer. Construct once
    (via `RagPipeline.build()`), call `.ingest()` once, then `.answer()`
    per question.
    """

    def __init__(
        self,
        settings: RagSettings,
        embedding_service: EmbeddingService,
        vector_store: VectorStoreManager,
        retriever: Retriever,
        reranker: Reranker,
    ) -> None:
        self._settings = settings
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._retriever = retriever
        self._reranker = reranker
        self._ingested = False

    @classmethod
    def build(cls, settings: Optional[RagSettings] = None) -> "RagPipeline":
        settings = settings or get_settings()
        embedding_service = EmbeddingService(settings)
        vector_store = VectorStoreManager(settings, embedding_service)
        retriever = Retriever(settings, vector_store)
        reranker = Reranker(settings)
        return cls(settings, embedding_service, vector_store, retriever, reranker)

    def ingest(self) -> int:
        """Loads, cleans, chunks, embeds, and indexes the configured
        document set. Returns the number of chunks indexed. Idempotent:
        re-running re-indexes (Qdrant upsert by fresh point IDs).
        """
        logger.info("Loading documents from %s", self._settings.docs_glob)
        raw_docs = load_documents(self._settings.docs_glob)

        logger.info("Chunking documents (size=%d, overlap=%d)", self._settings.chunk_size, self._settings.chunk_overlap)
        chunks = chunk_documents(raw_docs, self._settings)

        logger.info("Embedding + upserting %d chunk(s) into Qdrant", len(chunks))
        self._vector_store.index_documents(chunks)

        logger.info("Building sparse (BM25) index")
        self._retriever.build_sparse_index()

        self._ingested = True
        return len(chunks)

    def answer(self, question: str) -> RagAnswer:
        if not self._ingested:
            raise RuntimeError("Call ingest() before answer().")

        # Guard #1: for the local TF-IDF backend, a query with zero
        # vocabulary overlap produces a degenerate (all-zero) vector, for
        # which similarity is mathematically meaningless -- short-circuit
        # before even hitting the vector store.
        embeddings = self._embedding_service.embeddings
        if isinstance(embeddings, TfidfEmbeddings) and not embeddings.has_vocab_overlap(
            question
        ):
            logger.info("Query has no vocabulary overlap with corpus -- refusing")
            return RagAnswer(question, NO_CONTEXT_ANSWER, [], found_context=False)

        logger.info("Retrieving candidates for: %r", question)
        candidates = self._retriever.retrieve(question, k=self._settings.top_k)

        logger.info("Reranking %d candidate(s)", len(candidates))
        reranked = self._reranker.rerank(question, candidates)

        # Guard #2: the hallucination guard. If even the best reranked
        # match is below threshold, refuse rather than forward weak/
        # irrelevant context to the LLM.
        if not reranked or reranked[0].score < self._settings.similarity_threshold:
            logger.info(
                "Best score %.3f below threshold %.3f -- refusing to answer",
                reranked[0].score if reranked else -1.0,
                self._settings.similarity_threshold,
            )
            return RagAnswer(question, NO_CONTEXT_ANSWER, [], found_context=False)

        logger.info("Generating answer from %d reranked chunk(s)", len(reranked))
        return self._generate(question, reranked)

    def _generate(self, question: str, chunks: List[ScoredChunk]) -> RagAnswer:
        citations = [
            Citation(
                source=c.document.metadata.get("source", "unknown"),
                title=c.document.metadata.get("title", "unknown"),
                page=c.document.metadata.get("page", 1),
                chunk_id=c.document.metadata.get("chunk_id", ""),
            )
            for c in chunks
        ]
        context = "\n\n".join(
            format_context_block(
                f"{c.document.metadata.get('source')} p.{c.document.metadata.get('page', 1)}",
                c.document.page_content,
            )
            for c in chunks
        )

        if self._settings.rag_backend == "openai":
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(
                model=self._settings.llm_model,
                temperature=0,
                api_key=self._settings.openai_api_key,
            )
            chain = QA_PROMPT | llm | StrOutputParser()
            answer_text = chain.invoke({"context": context, "question": question})
        else:
            # Deterministic, template-based stand-in so the retrieval ->
            # rerank -> guardrail -> citation pipeline can be verified
            # end-to-end without a live LLM call.
            top = chunks[0].document
            content_lines = [
                ln.strip()
                for ln in top.page_content.strip().splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
            first_line = content_lines[0] if content_lines else top.page_content.strip()
            answer_text = (
                f"Based on {top.metadata.get('source')} (p.{top.metadata.get('page', 1)}): "
                f"{first_line}"
            )

        return RagAnswer(question, answer_text, citations, found_context=True)
