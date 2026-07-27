from rag.preprocessing import (
    PageCleaningOptions,
    clean_pages,
    clean_text,
    collapse_whitespace,
    is_empty_page,
    normalize_unicode,
    strip_headers_footers,
)


def test_collapse_whitespace_removes_duplicate_spaces_and_blank_lines():
    text = "Hello    world\n\n\n\nNext paragraph"
    assert collapse_whitespace(text) == "Hello world\n\nNext paragraph"


def test_normalize_unicode_folds_fullwidth_characters():
    assert normalize_unicode("\uff21\uff22\uff23") == "ABC"


def test_strip_headers_footers_removes_matching_lines():
    text = "Confidential\nReal content here\nPage 3"
    out = strip_headers_footers(text, patterns=[r"^Confidential$", r"^Page \d+$"])
    assert out == "Real content here"


def test_is_empty_page_detects_whitespace_only():
    assert is_empty_page("   \n\t  ")
    assert not is_empty_page("some text")


def test_clean_pages_drops_empty_pages_by_default():
    pages = ["Real content", "   ", "\n\n"]
    cleaned = clean_pages(pages)
    assert cleaned == ["Real content"]


def test_clean_text_preserves_paragraph_boundaries():
    text = "Para one.\n\nPara two."
    assert clean_text(text) == "Para one.\n\nPara two."
