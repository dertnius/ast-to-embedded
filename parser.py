"""
parser.py — Pandoc AST → semantic chunks

What this does:
  1. Calls `pandoc` as a subprocess to convert a markdown (or docx/rst/etc.)
     file into its JSON AST representation.
  2. Walks the AST tree recursively, collecting every "Block" node that lives
     under a heading.  Each heading becomes a new chunk boundary.
  3. Returns a flat list of DocumentChunk objects: {title, level, content,
     metadata}.  These are ready to be embedded or injected into an LLM prompt.

Why AST instead of raw text?
  - Chunking on AST Header nodes is semantically correct — a chunk never
    splits in the middle of a concept.
  - Section hierarchy (H1 → H2 → H3) is preserved in `ancestors` metadata
    so you can do scoped retrieval ("find auth decisions under Architecture").
  - Code blocks, tables, and lists survive as structured text rather than
    degenerating into indistinguishable prose.
"""

from __future__ import annotations

import json
import subprocess
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class DocumentChunk:
    """One semantic unit extracted from a document."""

    # The heading text that opens this chunk (empty string for a preamble chunk
    # that appears before the first heading).
    title: str

    # Heading depth: 1 = H1, 2 = H2, … 0 means pre-heading preamble.
    level: int

    # Plain-text content of everything under this heading, rendered by pandoc
    # so code blocks, tables, and lists are represented readably.
    content: str

    # Ordered list of ancestor heading titles, from outermost to direct parent.
    # E.g. ["Architecture", "Auth"] means this chunk is H3 under H2 "Auth"
    # which is under H1 "Architecture".
    ancestors: list[str] = field(default_factory=list)

    # Source file this chunk came from.
    source_file: str = ""

    # Character count — quick proxy for token estimation.
    char_count: int = field(init=False)

    def __post_init__(self) -> None:
        self.char_count = len(self.content)

    @property
    def full_path(self) -> str:
        """Human-readable breadcrumb: 'Architecture > Auth > Token refresh'."""
        parts = self.ancestors + ([self.title] if self.title else [])
        return " > ".join(parts) if parts else "(preamble)"

    def as_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "level": self.level,
            "content": self.content,
            "ancestors": self.ancestors,
            "source_file": self.source_file,
            "char_count": self.char_count,
            "full_path": self.full_path,
        }


# ---------------------------------------------------------------------------
# Pandoc helpers
# ---------------------------------------------------------------------------

def _run_pandoc_ast(path: Path) -> dict:
    """
    Run `pandoc <file> -t json` and return the parsed AST dict.

    Pandoc's JSON AST format (schema v1.23+):
      {
        "pandoc-api-version": [...],
        "meta": {...},
        "blocks": [ { "t": "Header", "c": [...] }, ... ]
      }

    We pass --wrap=none so that plain-text rendering later does not
    insert hard line-breaks at 72 chars.
    """
    cmd = [
        "pandoc",
        str(path),
        "--to", "json",
        "--wrap", "none",
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"pandoc failed for {path}:\n{result.stderr.strip()}"
        )
    return json.loads(result.stdout)


def _blocks_to_plain(blocks: list[dict], source_path: Path) -> str:
    """
    Re-render a list of pandoc AST block nodes back to plain markdown text.

    Strategy: wrap the blocks in a minimal valid AST document, pipe it back
    through pandoc as markdown output.  This preserves code fences, table
    formatting, etc. without us having to implement a renderer.
    """
    if not blocks:
        return ""

    # Reconstruct a minimal AST envelope around the block list.
    # We need the api-version; borrow it from any available file would be
    # ideal, but a fixed recent version is fine for rendering purposes.
    mini_ast = {
        "pandoc-api-version": [1, 23, 1],
        "meta": {},
        "blocks": blocks,
    }
    cmd = [
        "pandoc",
        "--from", "json",
        "--to", "markdown",
        "--wrap", "none",
    ]
    result = subprocess.run(
        cmd,
        input=json.dumps(mini_ast),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode != 0:
        raise RuntimeError(f"pandoc render failed: {result.stderr.strip()}")
    return result.stdout.strip()


# ---------------------------------------------------------------------------
# AST walking
# ---------------------------------------------------------------------------

def _inline_to_text(inlines: list[dict]) -> str:
    """
    Convert a list of pandoc Inline AST nodes to a plain string.

    Pandoc inlines include: Str, Space, SoftBreak, LineBreak, Emph, Strong,
    Code, Link, Image, …  We only care about the text content here.
    """
    parts: list[str] = []
    for node in inlines:
        t = node.get("t", "")
        c = node.get("c", "")
        if t == "Str":
            parts.append(c)
        elif t in ("Space", "SoftBreak", "LineBreak"):
            parts.append(" ")
        elif t in ("Emph", "Strong", "Strikeout", "Superscript", "Subscript",
                   "SmallCaps", "Quoted", "Span"):
            # These wrap another list of inlines — recurse.
            inner = c if isinstance(c, list) else []
            # Quoted: c = [quote_type, [inlines]]
            if t == "Quoted" and len(inner) == 2:
                inner = inner[1]
            # Span: c = [attrs, [inlines]]
            if t == "Span" and len(inner) == 2:
                inner = inner[1]
            parts.append(_inline_to_text(inner))
        elif t == "Code":
            # c = [attrs, code_string]
            parts.append(c[1] if isinstance(c, list) and len(c) > 1 else str(c))
        elif t == "Link":
            # c = [attrs, [inlines], target]
            parts.append(_inline_to_text(c[1]))
        elif t == "Image":
            # c = [attrs, [alt_inlines], target]
            alt = _inline_to_text(c[1])
            parts.append(f"[image: {alt}]")
        elif t == "RawInline":
            # c = [format, text] — skip raw HTML/LaTeX
            pass
        elif t == "Math":
            # c = [math_type, text]
            parts.append(c[1] if isinstance(c, list) and len(c) > 1 else "")
    return "".join(parts)


def _parse_blocks(
    blocks: list[dict],
    source_path: Path,
    ancestors: list[str],
) -> list[DocumentChunk]:
    """
    Recursively walk a list of pandoc Block nodes and return DocumentChunks.

    Algorithm:
      - Maintain a `current_heading` and accumulate body blocks.
      - When a Header node is encountered, flush the accumulated body as a
        chunk, then start a new accumulator under the new heading.
      - Heading levels determine ancestor stacks: encountering an H2 inside
        an H1 section means the H2 chunk's ancestors = [H1 title].
    """
    chunks: list[DocumentChunk] = []

    # Stack of (level, title) representing the current heading ancestry.
    heading_stack: list[tuple[int, str]] = []

    # Blocks accumulated since the last heading.
    body_blocks: list[dict] = []

    # Title/level for the *current* section being accumulated.
    current_title: str = ""
    current_level: int = 0

    def flush() -> None:
        """Emit a chunk for the blocks collected so far."""
        nonlocal body_blocks, current_title, current_level
        text = _blocks_to_plain(body_blocks, source_path)
        if text or current_title:
            chunks.append(DocumentChunk(
                title=current_title,
                level=current_level,
                content=text,
                ancestors=[t for _, t in heading_stack],
                source_file=str(source_path),
            ))
        body_blocks = []

    for block in blocks:
        t = block.get("t", "")

        if t == "Header":
            # c = [level, attrs, [inlines]]
            level, _attrs, inlines = block["c"]
            title = _inline_to_text(inlines).strip()

            # Flush whatever we had before this heading.
            flush()

            # Trim heading_stack to parent levels.
            # e.g. if we hit an H2 we pop everything >= H2.
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()

            # The current heading's ancestors are what remains in the stack.
            # We update current_title / current_level for the *next* flush.
            current_title = title
            current_level = level

            # Push this heading onto the stack for children.
            heading_stack.append((level, title))

        elif t == "Div":
            # Div wraps a sub-tree: c = [attrs, [blocks]]
            # Recurse into it, passing down the current ancestor context.
            _attrs, inner_blocks = block["c"]
            sub_chunks = _parse_blocks(
                inner_blocks,
                source_path,
                ancestors=[t for _, t in heading_stack],
            )
            # If there are sub-chunks it means inner_blocks had headers.
            # Flush current body first, then extend.
            if sub_chunks:
                flush()
                chunks.extend(sub_chunks)
            else:
                # No inner headers — treat as plain content block.
                body_blocks.append(block)

        else:
            # Any other block (Para, CodeBlock, Table, BulletList, …) goes
            # into the current section's body.
            body_blocks.append(block)

    # Don't forget the last section.
    flush()

    return chunks


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_document(path: str | Path) -> list[DocumentChunk]:
    """
    Parse a document file into a list of semantic DocumentChunks.

    Supported input formats: anything pandoc can read — .md, .docx, .rst,
    .html, .tex, .org, …

    Parameters
    ----------
    path:
        Path to the source document.

    Returns
    -------
    list[DocumentChunk]
        Ordered list of chunks, one per heading section (plus an optional
        preamble chunk for content before the first heading).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    ast = _run_pandoc_ast(path)
    blocks: list[dict] = ast.get("blocks", [])

    chunks = _parse_blocks(blocks, path, ancestors=[])
    return chunks
