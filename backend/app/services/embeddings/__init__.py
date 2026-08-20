"""
Embedding service — multilingual-e5-small, loaded once, thread-safe.
Adds "query: " / "passage: " prefixes required by E5 models.
Includes an LRU cache for query embeddings.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from abc import ABC, abstractmethod
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()


# ── Provider interface ────────────────────────────────────────────────────────

class EmbeddingProvider(ABC):
    @abstractmethod
    async def embed_query(self, text: str) -> list[float]:
        ...

    @abstractmethod
    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...


# ── SentenceTransformer implementation ───────────────────────────────────────

class E5EmbeddingProvider(EmbeddingProvider):
    """
    intfloat/multilingual-e5-small (384-dim, supports 100+ languages).
    Lazy-loaded to avoid startup cost when not needed.
    """

    def __init__(self) -> None:
        self._model: SentenceTransformer | None = None

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading embedding model: %s", settings.embedding_model)
            self._model = SentenceTransformer(settings.embedding_model)
            logger.info("Embedding model loaded")
        return self._model

    async def embed_query(self, text: str) -> list[float]:
        # Check cache first
        cache_key = hashlib.md5(f"q:{text}".encode()).hexdigest()
        cached = _query_cache.get(cache_key)
        if cached is not None:
            return cached

        vec = await asyncio.to_thread(
            self._get_model().encode, f"query: {text}", normalize_embeddings=True
        )
        result = vec.tolist()
        _query_cache[cache_key] = result
        return result

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = [f"passage: {t}" for t in texts]
        vecs = await asyncio.to_thread(
            self._get_model().encode,
            prefixed,
            batch_size=settings.embedding_batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return vecs.tolist()


# ── Simple LRU dict cache for query embeddings ────────────────────────────────

class _LRUCache(dict):
    """Simple bounded dict that evicts oldest entry when full."""
    def __init__(self, maxsize: int = 512):
        super().__init__()
        self._maxsize = maxsize
        self._order: list[str] = []

    def __setitem__(self, key: str, value):
        if key not in self:
            if len(self._order) >= self._maxsize:
                oldest = self._order.pop(0)
                super().__delitem__(oldest)
            self._order.append(key)
        super().__setitem__(key, value)


_query_cache: _LRUCache = _LRUCache(maxsize=512)

# ── Singleton ─────────────────────────────────────────────────────────────────

_provider: EmbeddingProvider | None = None


def get_embedding_provider() -> EmbeddingProvider:
    global _provider
    if _provider is None:
        _provider = E5EmbeddingProvider()
    return _provider


async def embed_query(text: str) -> list[float]:
    return await get_embedding_provider().embed_query(text)


async def embed_documents(texts: list[str]) -> list[list[float]]:
    return await get_embedding_provider().embed_documents(texts)
