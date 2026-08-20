"""
Retrieval service — Dense, Sparse (BM25-style keyword), and Hybrid (RRF).

Dense:   Qdrant vector search with HNSW indexing.
Sparse:  Qdrant scroll + Python-side TF-IDF scoring (no external BM25 server).
Hybrid:  Reciprocal Rank Fusion over dense + sparse result lists.

RRF formula:  score(d) = Σ  1 / (k + rank_i(d))   where k=60 (standard).
"""
from __future__ import annotations

import asyncio
import re
import time
from collections import defaultdict

from qdrant_client import QdrantClient, AsyncQdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.schemas import RetrievalResult

logger = get_logger(__name__)
settings = get_settings()


# ── Qdrant client (lazy) ──────────────────────────────────────────────────────

_client: AsyncQdrantClient | None = None


def get_qdrant() -> AsyncQdrantClient:
    global _client
    if _client is None:
        _client = AsyncQdrantClient(url=settings.qdrant_url)
    return _client


# ── Dense retrieval ───────────────────────────────────────────────────────────

async def dense_search(
    query_vector: list[float],
    top_k: int,
    lang_filter: str | None = None,
) -> list[RetrievalResult]:
    client = get_qdrant()
    qdrant_filter = None
    if lang_filter:
        qdrant_filter = Filter(
            must=[FieldCondition(key="language", match=MatchValue(value=lang_filter))]
        )

    hits = await client.search(
        collection_name=settings.qdrant_collection,
        query_vector=query_vector,
        limit=top_k,
        query_filter=qdrant_filter,
        with_payload=True,
    )

    return [
        RetrievalResult(
            chunk_id=h.payload.get("chunk_id", str(h.id)),
            text=h.payload.get("chunk_text", ""),
            score=float(h.score),
            metadata={k: v for k, v in h.payload.items() if k != "chunk_text"},
        )
        for h in hits
    ]


# ── Sparse / keyword retrieval ────────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def _bm25_score(query_tokens: list[str], doc_tokens: list[str]) -> float:
    """Simple BM25-inspired score (k1=1.5, b=0.75, avgdl=100)."""
    k1, b, avgdl = 1.5, 0.75, 100
    dl = len(doc_tokens)
    tf_map: dict[str, int] = defaultdict(int)
    for tok in doc_tokens:
        tf_map[tok] += 1
    score = 0.0
    for tok in set(query_tokens):
        tf = tf_map.get(tok, 0)
        if tf == 0:
            continue
        idf = 1.0  # simplified (no corpus-level DF)
        score += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / avgdl))
    return score


async def sparse_search(
    query: str,
    top_k: int,
    lang_filter: str | None = None,
) -> list[RetrievalResult]:
    """
    Fetch a larger scroll of candidates, score them with BM25, return top-K.
    This is a practical approximation — a production system would use a proper
    inverted index (e.g., Qdrant sparse vectors or Elasticsearch).
    """
    client = get_qdrant()
    qdrant_filter = None
    if lang_filter:
        qdrant_filter = Filter(
            must=[FieldCondition(key="language", match=MatchValue(value=lang_filter))]
        )

    # Scroll a moderate batch to score keyword matches
    scroll_limit = min(top_k * 10, 500)
    records, _ = await client.scroll(
        collection_name=settings.qdrant_collection,
        limit=scroll_limit,
        scroll_filter=qdrant_filter,
        with_payload=True,
        with_vectors=False,
    )

    query_tokens = _tokenize(query)
    scored: list[tuple[float, RetrievalResult]] = []
    for r in records:
        text = r.payload.get("chunk_text", "")
        doc_tokens = _tokenize(text)
        score = _bm25_score(query_tokens, doc_tokens)
        if score > 0:
            scored.append((
                score,
                RetrievalResult(
                    chunk_id=r.payload.get("chunk_id", str(r.id)),
                    text=text,
                    score=score,
                    metadata={k: v for k, v in r.payload.items() if k != "chunk_text"},
                ),
            ))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in scored[:top_k]]


# ── Hybrid — Reciprocal Rank Fusion ──────────────────────────────────────────

def _rrf_fuse(
    dense_results: list[RetrievalResult],
    sparse_results: list[RetrievalResult],
    k: int,
    top_k: int,
) -> list[RetrievalResult]:
    scores: dict[str, float] = defaultdict(float)
    by_id: dict[str, RetrievalResult] = {}

    for rank, r in enumerate(dense_results):
        scores[r.chunk_id] += 1.0 / (k + rank + 1)
        by_id[r.chunk_id] = r

    for rank, r in enumerate(sparse_results):
        scores[r.chunk_id] += 1.0 / (k + rank + 1)
        if r.chunk_id not in by_id:
            by_id[r.chunk_id] = r

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    results = []
    for chunk_id, rrf_score in fused:
        result = by_id[chunk_id].model_copy()
        result.score = round(rrf_score, 6)
        results.append(result)
    return results


# ── Unified search entry point ────────────────────────────────────────────────

async def search(
    query: str,
    query_vector: list[float],
    top_k: int | None = None,
    mode: str | None = None,
    lang_filter: str | None = None,
) -> list[RetrievalResult]:
    top_k = top_k or settings.top_k
    mode = mode or settings.retrieval_mode

    if mode == "dense":
        return await dense_search(query_vector, top_k, lang_filter)

    if mode == "sparse":
        return await sparse_search(query, top_k, lang_filter)

    # Hybrid (default)
    dense_task = dense_search(query_vector, top_k, lang_filter)
    sparse_task = sparse_search(query, top_k, lang_filter)
    dense_res, sparse_res = await asyncio.gather(dense_task, sparse_task)
    return _rrf_fuse(dense_res, sparse_res, k=settings.rrf_k, top_k=top_k)


# ── Health check ──────────────────────────────────────────────────────────────

async def health_check() -> dict:
    try:
        client = get_qdrant()
        info = await client.get_collection(settings.qdrant_collection)
        return {
            "qdrant": "ok",
            "collection": settings.qdrant_collection,
            "vectors": info.vectors_count,
        }
    except Exception as exc:
        return {"qdrant": "error", "detail": str(exc)}
