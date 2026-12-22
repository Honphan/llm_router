"""On-disk embedding cache keyed by (text content, embedder name, dimension, dtype)."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from llmrouter.embeddings.base import Embedder

log = logging.getLogger(__name__)


def cache_key(embedder: Embedder, texts: Sequence[str], dtype: str) -> str:
    digest = hashlib.sha256()
    digest.update(f"{embedder.name}|{embedder.dim}|{dtype}|{len(texts)}".encode())
    for text in texts:
        encoded = text.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()[:32]


def embed_cached(
    embedder: Embedder,
    texts: Sequence[str],
    cache_dir: str | Path | None,
    dtype: str = "float32",
) -> NDArray[np.floating]:
    """Embed ``texts``, reusing a cached array when content, embedder and dtype all match."""
    if dtype not in {"float32", "float16"}:
        raise ValueError(f"dtype must be float32 or float16, got {dtype}")
    if cache_dir is None:
        return embedder.embed(texts).astype(dtype)

    directory = Path(cache_dir)
    key = cache_key(embedder, texts, dtype)
    array_path = directory / f"{key}.npy"
    if array_path.exists():
        log.info("embedding cache hit: %s (%d texts)", array_path.name, len(texts))
        return np.load(array_path)

    embeddings = embedder.embed(texts).astype(dtype)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(array_path, embeddings)
    metadata = {
        "embedder": embedder.name,
        "dim": embedder.dim,
        "dtype": dtype,
        "n_texts": len(texts),
    }
    (directory / f"{key}.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    log.info("embedding cache write: %s (%d texts)", array_path.name, len(texts))
    return embeddings


class CachingEmbedder(Embedder):
    """Wrap an embedder so every ``embed`` call goes through the on-disk cache.

    Texts are embedded as their sorted unique set and mapped back, so two calls over the
    same set of texts (in any order, with any duplicates) share one cache entry. The
    wrapper keeps the inner embedder's ``name`` and ``dim``: it is the same embedding space.

    ``prime(texts)`` embeds a whole corpus once (one cache entry) and keeps it in memory;
    later calls on any subset of that corpus are answered from memory instead of creating a
    new cache entry per subset.
    """

    def __init__(
        self, inner: Embedder, cache_dir: str | Path | None, dtype: str = "float32"
    ) -> None:
        self._inner = inner
        self._cache_dir = cache_dir
        self._dtype = dtype
        self._memory: dict[str, int] = {}
        self._matrix: NDArray[np.floating] | None = None

    def prime(self, texts: Sequence[str]) -> None:
        """Embed ``texts`` (through the disk cache) and keep them in memory for later calls."""
        unique = sorted(set(texts))
        if not unique:
            return
        self._matrix = embed_cached(self._inner, unique, self._cache_dir, self._dtype)
        self._memory = {text: i for i, text in enumerate(unique)}

    @property
    def name(self) -> str:
        return self._inner.name

    @property
    def dim(self) -> int:
        return self._inner.dim

    def embed(self, texts: Sequence[str]) -> NDArray[np.floating]:
        if len(texts) == 0:
            return np.empty((0, self.dim), dtype=self._dtype)
        if self._matrix is not None and all(t in self._memory for t in texts):
            rows = np.fromiter((self._memory[t] for t in texts), np.int64, len(texts))
            return self._matrix[rows]
        unique = sorted(set(texts))
        position = {text: i for i, text in enumerate(unique)}
        embeddings = embed_cached(self._inner, unique, self._cache_dir, self._dtype)
        return embeddings[np.fromiter((position[t] for t in texts), np.int64, len(texts))]
