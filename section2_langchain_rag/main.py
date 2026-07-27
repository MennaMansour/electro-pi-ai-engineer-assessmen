"""
CLI entrypoint.

    python main.py "How long do I have to request a refund?"

Uses `RAG_BACKEND=local` (default) with embedded in-process Qdrant, so
this runs fully offline with no API keys or network access. Set
`RAG_BACKEND=openai` plus `OPENAI_API_KEY`, and optionally
`QDRANT_URL`/`QDRANT_API_KEY`/`COHERE_API_KEY`, for the production path.
"""

from __future__ import annotations

import logging
import sys

from rag import RagPipeline, get_settings

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s"
)
logger = logging.getLogger("main")


def main() -> None:
    settings = get_settings()
    question = " ".join(sys.argv[1:]) or "How long do I have to request a refund?"

    logger.info("Backend: %s", settings.rag_backend)
    pipeline = RagPipeline.build(settings)

    n_chunks = pipeline.ingest()
    logger.info("Indexed %d chunk(s)", n_chunks)

    result = pipeline.answer(question)

    print(f"\nQ: {result.question}")
    print(f"A: {result.answer}")
    print(result.format_sources())


if __name__ == "__main__":
    main()
