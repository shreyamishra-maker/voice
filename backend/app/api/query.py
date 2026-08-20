"""
Text and Voice query API routes.
"""
from __future__ import annotations

import time

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.core.analytics import get_analytics_store
from app.core.logging import get_logger
from app.models.schemas import AnswerResponse, QueryRequest
from app.pipelines import Abstain, get_orchestrator
from app.services.stt import transcribe

router = APIRouter(prefix="/api", tags=["query"])
logger = get_logger(__name__)


@router.post("/text/query", response_model=AnswerResponse)
async def text_query(req: QueryRequest) -> AnswerResponse:
    """Submit a text question and receive a grounded answer."""
    orchestrator = get_orchestrator()
    store = get_analytics_store()
    blocked = False

    try:
        result = await orchestrator.run(
            query=req.query,
            language=req.language,
            retrieval_mode=req.retrieval_mode,
            enable_reranker=req.enable_reranker,
        )
    except Abstain as exc:
        blocked = True
        store.record(
            grounded=False, abstained=True, blocked=True,
            latency={"total_ms": 0},
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    store.record(
        grounded=result.grounded,
        abstained=not result.grounded,
        blocked=blocked,
        latency=result.latency.model_dump(exclude_none=True),
    )
    return result


@router.post("/voice/query", response_model=AnswerResponse)
async def voice_query(
    audio: UploadFile = File(...),
    language: str | None = Form(None),
    retrieval_mode: str | None = Form(None),
    enable_reranker: bool | None = Form(None),
) -> AnswerResponse:
    """Upload audio, transcribe via Sarvam STT, then answer."""
    audio_bytes = await audio.read()

    try:
        stt_result = await transcribe(audio_bytes, audio.filename or "audio.webm")
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not stt_result.transcript.strip():
        raise HTTPException(status_code=400, detail="STT returned empty transcript.")

    orchestrator = get_orchestrator()
    store = get_analytics_store()
    blocked = False

    try:
        result = await orchestrator.run(
            query=stt_result.transcript,
            language=language or stt_result.language,
            retrieval_mode=retrieval_mode,
            enable_reranker=enable_reranker,
        )
    except Abstain as exc:
        blocked = True
        store.record(
            grounded=False, abstained=True, blocked=True,
            latency={"stt_ms": stt_result.latency_ms, "total_ms": stt_result.latency_ms},
        )
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Attach STT info to response
    result.transcript = stt_result.transcript
    result.latency.stt_ms = stt_result.latency_ms
    result.latency.total_ms = round(
        result.latency.total_ms + stt_result.latency_ms, 1
    )

    store.record(
        grounded=result.grounded,
        abstained=not result.grounded,
        blocked=blocked,
        latency=result.latency.model_dump(exclude_none=True),
    )
    return result
