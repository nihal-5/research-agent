"""Local embedding model via fastembed (ONNX, no PyTorch).

Why fastembed: ~33MB BGE-small model, runs on CPU in ~50ms for a 30-text batch
on an M2 Air. No MPS/CUDA setup. Pure ONNX runtime. Works offline after first
download.

Public API:
- get_embedder() -> Embedder | None        (None if model unavailable)
- Embedder.embed(texts) -> np.ndarray       (shape: [n, dim], L2-normalized)
- cosine(a, b) -> np.ndarray                (vectorized similarity)

Embeddings are cached on disk by (model_name, sha1(text)) so repeat chunks
across runs are free.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Iterable

import numpy as np

from research_agent.pipeline import cache

log = logging.getLogger(__name__)

_DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

_singleton: "Embedder | None | _Sentinel" = None


class _Sentinel:
    """Marker meaning 'we tried to load and it failed — don't retry every call'."""


def _key(model: str, text: str) -> str:
    return f"emb::{model}::{hashlib.sha1(text.encode('utf-8')).hexdigest()}"


class Embedder:
    def __init__(self, model_name: str = _DEFAULT_MODEL) -> None:
        # Lazy: don't import fastembed unless somebody actually instantiates.
        from fastembed import TextEmbedding
        log.info("Loading embedding model %s (first call downloads ~33MB)", model_name)
        self._model = TextEmbedding(model_name=model_name)
        self.model_name = model_name
        # bge-small-en-v1.5 is 384-d. Probe lazily on first embed to verify.
        self._dim: int | None = None

    @property
    def dim(self) -> int:
        if self._dim is None:
            v = self._raw_embed(["dim-probe"])
            self._dim = v.shape[1]
        return self._dim

    def _raw_embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        vecs = list(self._model.embed(texts))
        arr = np.asarray(vecs, dtype=np.float32)
        # L2-normalize so dot product == cosine.
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    def embed(self, texts: Iterable[str], *, use_cache: bool = True) -> np.ndarray:
        """Return [n, dim] L2-normalized embeddings. Cache-aware."""
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        if not use_cache:
            return self._raw_embed(texts)

        # Pull cached vectors; embed misses, write back.
        out: list[np.ndarray | None] = [None] * len(texts)
        misses: list[tuple[int, str]] = []
        for i, t in enumerate(texts):
            cached = cache._cache.get(_key(self.model_name, t))
            if isinstance(cached, np.ndarray):
                out[i] = cached
            else:
                misses.append((i, t))

        if misses:
            fresh = self._raw_embed([t for _, t in misses])
            for (idx, t), vec in zip(misses, fresh):
                out[idx] = vec
                # 30-day TTL for vectors (model can change underneath us)
                cache._cache.set(_key(self.model_name, t), vec, expire=30 * 24 * 3600)

        return np.stack(out)  # type: ignore[arg-type]


def get_embedder() -> Embedder | None:
    """Return a shared Embedder, or None if the model can't be loaded.

    Failure modes we want to survive:
    - fastembed not installed
    - First-time download fails (no network)
    - ONNX runtime incompatible with the platform
    """
    global _singleton
    if isinstance(_singleton, Embedder):
        return _singleton
    if isinstance(_singleton, _Sentinel):
        return None
    try:
        _singleton = Embedder()
        return _singleton
    except Exception as e:
        log.warning("Embedder unavailable, falling back to BM25 only: %s", e)
        _singleton = _Sentinel()
        return None


def cosine(query: np.ndarray, docs: np.ndarray) -> np.ndarray:
    """Cosine similarity between a single query vector and a batch.

    Both inputs must already be L2-normalized (Embedder.embed does this).
    Returns shape [n_docs] of values in [-1, 1].
    """
    if docs.size == 0:
        return np.zeros(0, dtype=np.float32)
    return docs @ query
