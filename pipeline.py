"""
pipeline.py — Source folder → target folder orchestration

What this does:
  Watches a source directory for markdown (and other pandoc-readable) files,
  parses each one into semantic chunks via parser.py, embeds them via
  embedder.py, and writes the enriched output to a target directory.

Target directory layout
-----------------------
  <target>/
    store/
      index.json        ← chunk metadata (title, content, ancestors, …)
      vectors.npy       ← embedding vectors (numpy float32, shape N×D)
    chunks/
      <stem>.chunks.json ← per-document chunk list (human-readable)
    manifest.json       ← which source files have been processed + hashes

The manifest lets the pipeline skip files that haven't changed since the
last run, making incremental re-indexing fast.

Supported source extensions (anything pandoc can read):
  .md  .markdown  .rst  .txt  .docx  .html  .htm  .org  .tex
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Literal

from .embedder import VectorStore, embed_chunks
from .parser import DocumentChunk, parse_document

log = logging.getLogger("doc_enricher.pipeline")

# Extensions pandoc can read that we process by default.
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({
    ".md", ".markdown", ".rst", ".txt",
    ".docx", ".html", ".htm", ".org", ".tex",
})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _file_hash(path: Path) -> str:
    """SHA-256 of file contents — used to detect changes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65_536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_manifest(target: Path) -> dict[str, str]:
    """Return {relative_path_str: sha256} from manifest.json, or {}."""
    p = target / "manifest.json"
    if p.exists():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_manifest(target: Path, manifest: dict[str, str]) -> None:
    with open(target / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def _write_chunks_json(target: Path, stem: str, chunks: list[DocumentChunk]) -> None:
    """Persist human-readable chunk list for a single document."""
    chunks_dir = target / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    out = chunks_dir / f"{stem}.chunks.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump([c.as_dict() for c in chunks], f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run(
    source_dir: str | Path,
    target_dir: str | Path,
    *,
    backend: Literal["openai", "local"] = "local",
    openai_api_key: str | None = None,
    openai_model: str = "text-embedding-3-small",
    local_model: str = "all-MiniLM-L6-v2",
    extensions: frozenset[str] | None = None,
    force: bool = False,
) -> dict:
    """
    Process all documents in source_dir → target_dir.

    Parameters
    ----------
    source_dir:
        Directory containing source documents (scanned recursively).
    target_dir:
        Output directory for chunks, vectors, and manifest.
    backend:
        Embedding backend — "local" (offline) or "openai".
    openai_api_key:
        OpenAI key (or set OPENAI_API_KEY env var).
    openai_model / local_model:
        Model identifiers passed through to embedder.py.
    extensions:
        File extensions to process.  Defaults to SUPPORTED_EXTENSIONS.
    force:
        If True, re-process all files even if unchanged.

    Returns
    -------
    dict with keys: processed, skipped, failed, duration_seconds
    """
    source_dir = Path(source_dir)
    target_dir = Path(target_dir)

    if not source_dir.is_dir():
        raise NotADirectoryError(f"Source directory not found: {source_dir}")

    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "chunks").mkdir(exist_ok=True)

    exts = extensions or SUPPORTED_EXTENSIONS
    store = VectorStore(target_dir / "store")
    manifest = _load_manifest(target_dir)

    stats = {"processed": 0, "skipped": 0, "failed": 0}
    t0 = time.perf_counter()

    # Collect all matching source files.
    source_files = sorted(
        p for p in source_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in exts
    )

    if not source_files:
        log.warning("No supported documents found in %s", source_dir)

    for src in source_files:
        rel = str(src.relative_to(source_dir))
        sha = _file_hash(src)

        # Skip if unchanged (unless --force).
        if not force and manifest.get(rel) == sha:
            log.debug("SKIP (unchanged): %s", rel)
            stats["skipped"] += 1
            continue

        log.info("PROCESSING: %s", rel)
        try:
            chunks: list[DocumentChunk] = parse_document(src)

            if not chunks:
                log.warning("  → No chunks extracted from %s", rel)
                stats["skipped"] += 1
                continue

            embed_chunks(
                chunks,
                store,
                backend=backend,
                openai_api_key=openai_api_key,
                openai_model=openai_model,
                local_model=local_model,
            )

            _write_chunks_json(target_dir, src.stem, chunks)
            manifest[rel] = sha
            log.info("  → %d chunks embedded", len(chunks))
            stats["processed"] += 1

        except Exception as exc:
            log.error("  → FAILED: %s", exc)
            stats["failed"] += 1

    _save_manifest(target_dir, manifest)
    stats["duration_seconds"] = round(time.perf_counter() - t0, 2)
    stats["total_chunks_in_store"] = store.chunk_count
    return stats


def query(
    target_dir: str | Path,
    question: str,
    *,
    top_k: int = 5,
    backend: Literal["openai", "local"] = "local",
    openai_api_key: str | None = None,
    openai_model: str = "text-embedding-3-small",
    local_model: str = "all-MiniLM-L6-v2",
) -> list[dict]:
    """
    Semantic search over the embedded store in target_dir.

    Returns the top-k most relevant chunks for `question`, sorted by
    cosine similarity descending.  Each result dict has:
        title, content, ancestors, full_path, source_file, score
    """
    target_dir = Path(target_dir)
    store = VectorStore(target_dir / "store")

    if store.chunk_count == 0:
        log.warning("Store is empty — run the pipeline first.")
        return []

    # Embed the query with the same backend/model used during indexing.
    import numpy as np
    if backend == "openai":
        from .embedder import _embed_openai
        vec = _embed_openai([question], openai_api_key, openai_model)[0]
    else:
        from .embedder import _embed_local
        vec = _embed_local([question], local_model)[0]

    return store.search(np.array(vec, dtype=np.float32), top_k=top_k)
