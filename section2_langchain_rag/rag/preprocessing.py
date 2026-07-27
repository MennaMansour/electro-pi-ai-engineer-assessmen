"""
Document preprocessing/cleaning, applied before chunking.

Kept deliberately independent of chunking/embedding so it can be unit
tested (and reused) on its own -- a chunker should receive already-clean
text, not have cleanup logic tangled into it.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence

_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_BLANK_LINE_RE = re.compile(r"\n{3,}")
_TRAILING_WS_RE = re.compile(r"[ \t]+\n")


@dataclass
class PageCleaningOptions:
    """Toggles for `clean_text`, so callers can opt in/out per source type."""

    normalize_unicode: bool = True
    collapse_whitespace: bool = True
    strip_headers_footers: bool = False
    header_footer_patterns: Sequence[str] = field(default_factory=tuple)
    drop_empty_pages: bool = True


def normalize_unicode(text: str) -> str:
    """NFKC-normalizes text so visually-identical characters (e.g. curly vs.
    straight quotes, full-width vs. half-width digits) compare/embed
    consistently.
    """
    return unicodedata.normalize("NFKC", text)


def collapse_whitespace(text: str) -> str:
    """Removes duplicated spaces/tabs and collapses 3+ newlines down to a
    single blank line, while preserving intentional paragraph breaks
    (a single blank line between paragraphs is kept as-is).
    """
    text = _TRAILING_WS_RE.sub("\n", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_BLANK_LINE_RE.sub("\n\n", text)
    return text.strip()


def strip_headers_footers(text: str, patterns: Iterable[str]) -> str:
    """Removes recurring header/footer lines (e.g. 'Confidential - Yalla Eats',
    page-number-only lines) matched by caller-supplied regex patterns.

    Left as an explicit opt-in with caller-supplied patterns rather than
    guessed automatically, since header/footer detection is highly
    document-specific and a wrong guess silently deletes real content.
    """
    compiled = [re.compile(p) for p in patterns]
    lines = text.splitlines()
    kept = [ln for ln in lines if not any(p.match(ln.strip()) for p in compiled)]
    return "\n".join(kept)


def is_empty_page(text: str) -> bool:
    """True if a page/section has no meaningful content once whitespace and
    punctuation-only artifacts are discounted.
    """
    stripped = re.sub(r"[\s\W]+", "", text)
    return len(stripped) == 0


def clean_text(text: str, options: Optional[PageCleaningOptions] = None) -> str:
    """Applies the configured cleaning steps, in order, preserving paragraph
    boundaries (blank lines) throughout so downstream chunking still
    respects natural section breaks.
    """
    options = options or PageCleaningOptions()

    if options.strip_headers_footers and options.header_footer_patterns:
        text = strip_headers_footers(text, options.header_footer_patterns)
    if options.normalize_unicode:
        text = normalize_unicode(text)
    if options.collapse_whitespace:
        text = collapse_whitespace(text)
    return text


def clean_pages(
    pages: List[str], options: Optional[PageCleaningOptions] = None
) -> List[str]:
    """Cleans a list of page/section texts and, if configured, drops pages
    that end up empty after cleaning (e.g. a page that was only a header
    and a page number).
    """
    options = options or PageCleaningOptions()
    cleaned = [clean_text(p, options) for p in pages]
    if options.drop_empty_pages:
        cleaned = [p for p in cleaned if not is_empty_page(p)]
    return cleaned
