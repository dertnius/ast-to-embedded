"""
embedder.py — Chunk → vector embedding pipeline

What this does:
  Takes DocumentChunk objects from parser.py and produces dense vector
  embeddings for each one.  Embeddings are stored in a simple JSON-based
  vector store on disk so they survive process restarts without needing a
  full vector database.

Two embedding backends are supported:
  - "openai"  → text-embedding-3-small via the OpenAI API  (requires
                OPENAI_API_KEY env var or explicit api_key argument)
  - "local"   → sentence-transformers running fully offline via the
                `sentence-transformers` package  (no API key needed)

The vector store is a directory:
  <target_dir>/
    index.json          ← chunk metadata + file pointer
    vectors.npy         ← numpy array, shape (N, D)

Similarity search returns the top-k chunks by cosine similarity, ready
to be injected into an LLM prompt as context.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

import numpy as np

from .parser import DocumentChunk


# ---------------------------------------------------------------------------
# Embedding backends
# ---------------------------------------------------------------------------

def _embed_openai(texts: list[str], api_key: str | None, model: str) -> np.ndarray:
    """
    Call the OpenAI embeddings endpoint.

    We batch in groups of 100 to stay inside the per-request limit.
    Each text is first truncated to 8 000 chars (~2 000 tokens) so long
    chunks don't get silently dropped by the API.
    """
    try:
        from openai import OpenAI  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Install openai: pip install openai"
        ) from exc

    client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    BATCH = 100
    MAX_CHARS = 8_000
    all_vectors: list[list[float]] = []

    for i in range(0, len(texts), BATCH):
        batch = [t[:MAX_CHARS] for t in texts[i : i + BATCH]]
        response = client.embeddings.create(input=batch, model=model)
        # Sort by index in case the API reorders (it shouldn't, but be safe).
        sorted_data = sorted(response.data, key=lambda d: d.index)
        all_vectors.extend(d.embedding for d in sorted_data)

    return np.array(all_vectors, dtype=np.float32)


def _embed_local(texts: list[str], model_name: str) -> np.ndarray:
    """
    Embed with a local sentence-transformers model.

    The model is downloaded once and cached in ~/.cache/huggingface on
    first use.  Subsequent calls are fully offline.
    """
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Install sentence-transformers: pip install sentence-transformers"
        ) from exc

    model = SentenceTransformer(model_name)
    # encode() returns a numpy array by default.
    vectors = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    return vectors.astype(np.float32)


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------

class VectorStore:
    """
    Persistent flat-file vector store.

    Layout on disk
    --------------
    <store_dir>/
        index.json   — list of chunk metadata dicts (title, content, …)
        vectors.npy  — numpy float32 array of shape (N, embedding_dim)

    All similarity search is done in-process with numpy; this is fast
    enough for tens of thousands of chunks and avoids any external
    database dependency.
    """

    INDEX_FILE = "index.json"
    VECTORS_FILE = "vectors.npy"

    def __init__(self, store_dir: str | Path) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._index: list[dict] = []
        self._vectors: np.ndarray | None = None
        self._load_if_exists()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load_if_exists(self) -> None:
        """Load existing index + vectors if the store directory is populated."""
        idx_path = self.store_dir / self.INDEX_FILE
        vec_path = self.store_dir / self.VECTORS_FILE

        if idx_path.exists() and vec_path.exists():
            with open(idx_path, encoding="utf-8") as f:
                self._index = json.load(f)
            self._vectors = np.load(str(vec_path))

    def _save(self) -> None:
        with open(self.store_dir / self.INDEX_FILE, "w", encoding="utf-8") as f:
            json.dump(self._index, f, ensure_ascii=False, indent=2)
        np.save(str(self.store_dir / self.VECTORS_FILE), self._vectors)

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add(self, chunks: list[DocumentChunk], vectors: np.ndarray) -> None:
        """
        Append chunks + their embedding vectors to the store.

        Existing entries for the same source_file are removed first so
        re-processing a document does not create duplicates.
        """
        if len(chunks) != vectors.shape[0]:
            raise ValueError(
                f"Chunk count ({len(chunks)}) != vector count ({vectors.shape[0]})"
            )

        # Remove stale entries for source files we're about to re-add.
        source_files = {c.source_file for c in chunks}
        keep_mask = [
            i for i, m in enumerate(self._index)
            if m.get("source_file") not in source_files
        ]
        if keep_mask and self._vectors is not None:
            kept_meta = [self._index[i] for i in keep_mask]
            kept_vecs = self._vectors[keep_mask]
        else:
            kept_meta = []
            kept_vecs = None

        new_meta = [c.as_dict() for c in chunks]
        if kept_vecs is not None and len(kept_vecs):
            self._vectors = np.vstack([kept_vecs, vectors])
        else:
            self._vectors = vectors
        self._index = kept_meta + new_meta

        self._save()

    # ------------------------------------------------------------------
    # Read / search
    # ------------------------------------------------------------------

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[dict]:
        """
        Return the top-k most similar chunks (cosine similarity).

        Parameters
        ----------
        query_vector:
            1-D float32 array of the same dimension as stored vectors.
        top_k:
            How many results to return.

        Returns
        -------
        list of chunk metadata dicts, sorted by descending similarity.
        Each dict has an extra "score" key (float, 0–1).
        """
        if self._vectors is None or len(self._index) == 0:
            return []

        # Cosine similarity = dot product after L2 normalisation.
        q = query_vector / (np.linalg.norm(query_vector) + 1e-10)
        norms = np.linalg.norm(self._vectors, axis=1, keepdims=True) + 1e-10
        normed = self._vectors / norms
        scores = (normed @ q).tolist()

        # Pair scores with metadata, sort descending.
        ranked = sorted(
            zip(scores, self._index), key=lambda x: x[0], reverse=True
        )
        results = []
        for score, meta in ranked[:top_k]:
            results.append({**meta, "score": round(float(score), 4)})
        return results

    @property
    def chunk_count(self) -> int:
        return len(self._index)


# ---------------------------------------------------------------------------
# High-level embed function
# ---------------------------------------------------------------------------

def embed_chunks(
    chunks: list[DocumentChunk],
    store: VectorStore,
    backend: Literal["openai", "local"] = "local",
    *,
    openai_api_key: str | None = None,
    openai_model: str = "text-embedding-3-small",
    local_model: str = "all-MiniLM-L6-v2",
) -> None:
    """
    Embed a list of DocumentChunks and persist them in the VectorStore.

    Each chunk is embedded as:
        "<full_path>\\n\\n<content>"
    so the retrieval model sees the section hierarchy alongside the text.

    Parameters
    ----------
    chunks:
        Output of parser.parse_document().
    store:
        VectorStore instance pointing at the target directory.
    backend:
        "openai" (API) or "local" (sentence-transformers, offline).
    openai_api_key:
        Explicit key; falls back to OPENAI_API_KEY env var.
    openai_model:
        OpenAI embedding model name.
    local_model:
        Sentence-transformers model name (downloaded on first use).
    """
    if not chunks:
        return

    # Build text inputs: hierarchy prefix + chunk body.
    texts = [f"{c.full_path}\n\n{c.content}" for c in chunks]

    if backend == "openai":
        vectors = _embed_openai(texts, openai_api_key, openai_model)
    else:
        vectors = _embed_local(texts, local_model)

    store.add(chunks, vectors)
