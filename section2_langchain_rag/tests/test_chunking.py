from rag.chunking import LoadedDocument, chunk_documents
from rag.config import RagSettings


def test_chunk_documents_attaches_required_metadata():
    doc = LoadedDocument(
        path="docs/faq.md",
        title="FAQ",
        pages=["# FAQ\n\n" + ("Some policy text. " * 100)],
    )
    settings = RagSettings(chunk_size=200, chunk_overlap=40)

    chunks = chunk_documents([doc], settings)

    assert len(chunks) > 1
    for i, chunk in enumerate(chunks):
        meta = chunk.metadata
        assert meta["source"] == "faq.md"
        assert meta["title"] == "FAQ"
        assert meta["page"] == 1
        assert meta["chunk_id"] == f"faq.md:p1:c{i}"
        assert meta["token_count"] > 0


def test_chunk_documents_falls_back_to_filename_when_no_title():
    doc = LoadedDocument(path="docs/untitled.md", title=None, pages=["plain text"])
    settings = RagSettings()

    chunks = chunk_documents([doc], settings)

    assert chunks[0].metadata["title"] == "untitled.md"
