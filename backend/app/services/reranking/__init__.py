"""
Reranking service — cross-encoder (ms-marco-MiniLM-L-6-v2).
Optional: skipped when enable_reranker=False for latency experiments.
"""
from __future__ import annotations

import asyncio

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.schemas import RetrievalResult

logger = get_logger(__name__)
settings = get_settings()

_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is None:
        try:
            from sentence_transformers import CrossEncoder
            logger.info("Loading reranker: %s", settings.reranker_model)
            _reranker = CrossEncoder(settings.reranker_model)
            logger.info("Reranker loaded")
        except Exception as exc:
            logger.warning("Could not load reranker (%s) — reranking disabled", exc)
            _reranker = None
    return _reranker


def _rerank_sync(query: str, candidates: list[RetrievalResult], top_k: int) -> list[RetrievalResult]:
    model = _get_reranker()
    if model is None:
        return candidates[:top_k]

    pairs = [(query, r.text) for r in candidates]
    scores = model.predict(pairs)

    ranked = sorted(
        zip(scores, candidates),
        key=lambda x: x[0],
        reverse=True,
    )[:top_k]

    results = []
    for score, result in ranked:
        r = result.model_copy()
        r.rerank_score = float(score)
        results.append(r)
    return results


async def rerank(
    query: str,
    candidates: list[RetrievalResult],
    top_k: int | None = None,
    enabled: bool | None = None,
) -> list[RetrievalResult]:
    """Rerank candidates. Returns top_k results, each with rerank_score."""
    top_k = top_k or settings.rerank_top_k
    use_reranker = enabled if enabled is not None else settings.enable_reranker

    if not use_reranker or not candidates:
        return candidates[:top_k]

    return await asyncio.to_thread(_rerank_sync, query, candidates, top_k)
