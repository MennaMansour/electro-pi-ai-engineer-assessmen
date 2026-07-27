from langchain_core.documents import Document

from rag.config import RagSettings
from rag.retriever import Retriever
from rag.vector_store import ScoredChunk


class _FakeVectorStore:
    """Stands in for VectorStoreManager so RRF fusion can be tested in
    isolation, without spinning up Qdrant."""

    def __init__(self, dense_hits, corpus):
        self._dense_hits = dense_hits
        self._corpus = corpus

    def dense_search(self, query, k):
        return self._dense_hits[:k]

    def all_documents(self):
        return self._corpus


def _doc(chunk_id: str, text: str) -> Document:
    return Document(page_content=text, metadata={"chunk_id": chunk_id})


def test_rrf_favors_a_chunk_ranked_well_in_both_signals():
    doc_a = _doc("a", "refund policy details for late cold or incorrect orders")
    doc_b = _doc("b", "courier payout schedule and shift bonuses")
    doc_c = _doc("c", "restaurant onboarding steps and menu setup")

    # Dense search ranks "a" first -- the query is a near-paraphrase of it.
    dense_hits = [
        ScoredChunk(document=doc_a, score=0.9),
        ScoredChunk(document=doc_b, score=0.4),
        ScoredChunk(document=doc_c, score=0.2),
    ]
    corpus = [doc_a, doc_b, doc_c]

    settings = RagSettings(top_k=3)
    retriever = Retriever(settings, _FakeVectorStore(dense_hits, corpus))
    retriever.build_sparse_index()  # BM25 will also rank "a" first (lexical overlap)

    results = retriever.retrieve("refund policy for late orders", k=3)

    assert results, "expected fused results"
    # "a" ranks first in BOTH the dense and sparse signals, so RRF must
    # place it first in the fused ranking.
    assert results[0].document.metadata["chunk_id"] == "a"


def test_retrieve_returns_empty_list_on_empty_corpus():
    settings = RagSettings(top_k=3)
    retriever = Retriever(settings, _FakeVectorStore([], []))
    retriever.build_sparse_index()

    assert retriever.retrieve("anything") == []
