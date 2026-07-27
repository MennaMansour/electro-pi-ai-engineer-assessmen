"""
Document loading + chunking, with rich per-chunk metadata.

Loading is intentionally simple (this project's corpus is short internal
markdown policy docs, one "page" == one file), but the chunk metadata
schema is written generically enough to extend to real multi-page PDFs
later: `page` defaults to 1 for single-page markdown sources, and a real
PDF loader would just populate it per-page instead.
"""

from __future__ import annotations

import glob
import logging
import os
import re
from dataclasses import dataclass
from typing import List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import RagSettings
from .preprocessing import PageCleaningOptions, clean_pages

logger = logging.getLogger(__name__)

_TITLE_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)


@dataclass
class LoadedDocument:
    """A single source file, split into one or more logical pages."""

    path: str
    title: Optional[str]
    pages: List[str]


def _extract_title(text: str) -> Optional[str]:
    """Pulls the first Markdown H1 as a human-readable document title, for
    friendlier citations than a bare filename.
    """
    match = _TITLE_RE.search(text)
    return match.group(1).strip() if match else None


def load_documents(docs_glob: str) -> List[LoadedDocument]:
    """Loads every file matched by `docs_glob`. Each file is treated as a
    single page (page=1) since the current corpus is short markdown, not
    paginated PDFs -- see module docstring for how this extends.
    """
    paths = sorted(glob.glob(docs_glob))
    if not paths:
        logger.warning("No documents matched glob %r", docs_glob)

    loaded: List[LoadedDocument] = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        loaded.append(
            LoadedDocument(path=path, title=_extract_title(text), pages=[text])
        )
    return loaded


def _estimate_token_count(text: str) -> int:
    """Cheap, dependency-free token estimate (~4 chars/token for English)
    used only for metadata/reporting, not for anything correctness-critical.
    """
    return max(1, len(text) // 4)


def chunk_documents(
    documents: List[LoadedDocument],
    settings: RagSettings,
    cleaning_options: Optional[PageCleaningOptions] = None,
) -> List[Document]:
    """Cleans, splits, and attaches metadata to every chunk.

    Chunk size/overlap come from `settings` (defaults: 700/150, see
    config.py for the reasoning) rather than being hardcoded here, so
    they're tunable in one place.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n## ", "\n\n", "\n", " ", ""],
    )

    all_chunks: List[Document] = []
    for doc in documents:
        cleaned_pages = clean_pages(doc.pages, cleaning_options)
        filename = os.path.basename(doc.path)

        for page_num, page_text in enumerate(cleaned_pages, start=1):
            pieces = splitter.split_text(page_text)
            for i, piece in enumerate(pieces):
                chunk_id = f"{filename}:p{page_num}:c{i}"
                all_chunks.append(
                    Document(
                        page_content=piece,
                        metadata={
                            "source": filename,
                            "path": doc.path,
                            "title": doc.title or filename,
                            "page": page_num,
                            "chunk_id": chunk_id,
                            "chunk_index": i,
                            "token_count": _estimate_token_count(piece),
                        },
                    )
                )

    logger.info(
        "Chunked %d document(s) into %d chunk(s)", len(documents), len(all_chunks)
    )
    return all_chunks
