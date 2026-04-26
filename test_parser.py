"""
tests/test_parser.py — Unit tests for the pandoc AST parser

These tests require pandoc to be installed and on PATH.
Run with:  pytest tests/ -v
"""

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

# Check pandoc is available before running any test.
def _pandoc_available() -> bool:
    try:
        subprocess.run(["pandoc", "--version"], capture_output=True, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


pytestmark = pytest.mark.skipif(
    not _pandoc_available(), reason="pandoc not found on PATH"
)


from doc_enricher.parser import DocumentChunk, parse_document


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_MD = textwrap.dedent("""\
# Architecture

This doc describes the system.

## Auth

We use JWT.

### Token Refresh

Tokens expire after 15 minutes.

## Database

PostgreSQL 16.

## Caching

Redis for session data.
""")


@pytest.fixture()
def sample_md(tmp_path: Path) -> Path:
    p = tmp_path / "architect.md"
    p.write_text(SAMPLE_MD, encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestParseDocument:
    def test_returns_list_of_chunks(self, sample_md):
        chunks = parse_document(sample_md)
        assert isinstance(chunks, list)
        assert len(chunks) > 0
        assert all(isinstance(c, DocumentChunk) for c in chunks)

    def test_chunk_titles_match_headings(self, sample_md):
        chunks = parse_document(sample_md)
        titles = [c.title for c in chunks]
        assert "Architecture" in titles
        assert "Auth" in titles
        assert "Token Refresh" in titles
        assert "Database" in titles
        assert "Caching" in titles

    def test_ancestors_populated_correctly(self, sample_md):
        chunks = parse_document(sample_md)
        # "Token Refresh" (H3) should have ancestors ["Architecture", "Auth"]
        token_chunk = next(c for c in chunks if c.title == "Token Refresh")
        assert token_chunk.ancestors == ["Architecture", "Auth"]

    def test_level_numbers_are_correct(self, sample_md):
        chunks = parse_document(sample_md)
        by_title = {c.title: c for c in chunks}
        assert by_title["Architecture"].level == 1
        assert by_title["Auth"].level == 2
        assert by_title["Token Refresh"].level == 3

    def test_content_non_empty_for_sections_with_body(self, sample_md):
        chunks = parse_document(sample_md)
        arch = next(c for c in chunks if c.title == "Architecture")
        assert "system" in arch.content.lower()

    def test_full_path_breadcrumb(self, sample_md):
        chunks = parse_document(sample_md)
        token_chunk = next(c for c in chunks if c.title == "Token Refresh")
        assert token_chunk.full_path == "Architecture > Auth > Token Refresh"

    def test_source_file_is_set(self, sample_md):
        chunks = parse_document(sample_md)
        assert all(c.source_file == str(sample_md) for c in chunks)

    def test_char_count_is_positive(self, sample_md):
        chunks = parse_document(sample_md)
        # At least some chunks should have non-zero char count
        assert any(c.char_count > 0 for c in chunks)

    def test_as_dict_has_expected_keys(self, sample_md):
        chunks = parse_document(sample_md)
        d = chunks[0].as_dict()
        for key in ("title", "level", "content", "ancestors", "source_file",
                    "char_count", "full_path"):
            assert key in d

    def test_file_not_found_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            parse_document(tmp_path / "nonexistent.md")


class TestCodeBlock:
    def test_code_block_preserved(self, tmp_path):
        md = tmp_path / "code.md"
        md.write_text(textwrap.dedent("""\
            # Code Section

            Here is some Python:

            ```python
            def hello():
                return "world"
            ```
        """), encoding="utf-8")
        chunks = parse_document(md)
        code_chunk = next(c for c in chunks if c.title == "Code Section")
        # The code block content should appear somewhere in the chunk text.
        assert "hello" in code_chunk.content or "python" in code_chunk.content.lower()


class TestPreamble:
    def test_preamble_chunk_created(self, tmp_path):
        md = tmp_path / "preamble.md"
        md.write_text(textwrap.dedent("""\
            This text is before any heading.

            # Section One

            Content.
        """), encoding="utf-8")
        chunks = parse_document(md)
        # First chunk should be the preamble (level 0, empty title).
        preamble = chunks[0]
        assert preamble.level == 0
        assert preamble.title == ""
        assert "before" in preamble.content.lower()
