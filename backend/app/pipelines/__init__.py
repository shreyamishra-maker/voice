"""
RAG Orchestrator — structured pipeline with per-stage timing and error recovery.

Pipeline:
  Input Validation → Input Guardrail → Embed Query → Retrieve
  → Retrieval Guardrail → Rerank → Generate → Grounding Guardrail → Response
"""
from __future__ import annotations

import time

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.schemas import AnswerResponse, LatencyBreakdown, RetrievalResult
from app.services import embeddings, guardrails, llm, reranking, retrieval

logger = get_logger(__name__)
settings = get_settings()

_ABSTAIN_MSG = (
    "I don't have enough reliable information in the retrieved dataset "
    "to answer that confidently."
)


class Abstain(Exception):
    """Raised by the orchestrator when guardrails block an answer."""


class RAGOrchestrator:
    """
    Fully async, structured orchestration of the VaaniRAG pipeline.
    Each stage is timed and logged independently.
    """

    async def run(
        self,
        query: str,
        language: str | None = None,
        retrieval_mode: str | None = None,
        enable_reranker: bool | None = None,
    ) -> AnswerResponse:
        t_total = time.perf_counter()
        lat = LatencyBreakdown()

        # ── Stage 1: Input guardrail ────────────────────────────────────────
        if settings.enable_guardrails:
            gr = guardrails.check_input(query)
            if not gr.passed:
                raise Abstain(gr.reason)

        # ── Stage 2: Embed query ────────────────────────────────────────────
        t = time.perf_counter()
        query_vector = await embeddings.embed_query(query)
        lat.embedding_ms = round((time.perf_counter() - t) * 1000, 1)
        logger.debug("Embedding: %.1f ms", lat.embedding_ms)

        # ── Stage 3: Retrieve ───────────────────────────────────────────────
        t = time.perf_counter()
        lang_filter = language if language and len(language) <= 5 else None
        candidates = await retrieval.search(
            query=query,
            query_vector=query_vector,
            top_k=settings.top_k,
            mode=retrieval_mode,
            lang_filter=lang_filter,
        )
        lat.retrieval_ms = round((time.perf_counter() - t) * 1000, 1)
        logger.debug("Retrieved %d candidates in %.1f ms", len(candidates), lat.retrieval_ms)

        # ── Stage 4: Retrieval guardrail ────────────────────────────────────
        if settings.enable_guardrails:
            gr = guardrails.check_retrieval(candidates)
            if not gr.passed:
                lat.total_ms = round((time.perf_counter() - t_total) * 1000, 1)
                return AnswerResponse(
                    query=query,
                    answer=gr.reason or _ABSTAIN_MSG,
                    sources=[],
                    grounded=False,
                    confidence=0.0,
                    latency=lat,
                    language=language,
                )

        # ── Stage 5: Rerank ─────────────────────────────────────────────────
        t = time.perf_counter()
        use_reranker = enable_reranker if enable_reranker is not None else settings.enable_reranker
        final_sources = await reranking.rerank(
            query=query,
            candidates=candidates,
            top_k=settings.rerank_top_k,
            enabled=use_reranker,
        )
        rerank_ms = round((time.perf_counter() - t) * 1000, 1)
        if use_reranker:
            lat.reranking_ms = rerank_ms
        logger.debug("Reranking: %.1f ms (%d → %d)", rerank_ms, len(candidates), len(final_sources))

        # ── Stage 6: Generate answer ─────────────────────────────────────────
        t = time.perf_counter()
        try:
            answer_text, lat.generation_ms = await llm.generate(query, final_sources)
        except RuntimeError as exc:
            logger.error("LLM generation error: %s", exc)
            raise Abstain(str(exc)) from exc

        # ── Stage 7: Grounding guardrail ────────────────────────────────────
        grounded = True
        if settings.enable_guardrails:
            gr = guardrails.check_grounding(answer_text, final_sources)
            grounded = gr.passed
            if not gr.passed:
                logger.warning("Grounding check failed: %s", gr.reason)

        lat.total_ms = round((time.perf_counter() - t_total) * 1000, 1)
        best_score = max((r.rerank_score or r.score) for r in final_sources) if final_sources else 0.0

        logger.info(
            "Pipeline complete: %.1f ms total | emb=%.1f ret=%.1f gen=%.1f",
            lat.total_ms, lat.embedding_ms, lat.retrieval_ms, lat.generation_ms,
        )

        return AnswerResponse(
            query=query,
            answer=answer_text,
            sources=final_sources,
            grounded=grounded,
            confidence=round(best_score, 3),
            latency=lat,
            language=language,
        )


# Module-level singleton
_orchestrator: RAGOrchestrator | None = None


def get_orchestrator() -> RAGOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = RAGOrchestrator()
    return _orchestrator
