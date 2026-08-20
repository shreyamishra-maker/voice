"""
Pydantic models for all pipeline I/O. Every stage has typed input + output.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


# ── STT ─────────────────────────────────────────────────────────────────────

class STTResult(BaseModel):
    transcript: str
    language: str = "unknown"
    confidence: float | None = None
    latency_ms: float = 0.0


# ── Query ────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    language: str | None = None
    retrieval_mode: str | None = None   # override per-request
    enable_reranker: bool | None = None


class VoiceQueryRequest(BaseModel):
    language: str | None = None
    retrieval_mode: str | None = None
    enable_reranker: bool | None = None


# ── Retrieval ────────────────────────────────────────────────────────────────

class RetrievalResult(BaseModel):
    chunk_id: str
    text: str
    score: float
    rerank_score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# ── Answer ───────────────────────────────────────────────────────────────────

class LatencyBreakdown(BaseModel):
    stt_ms: float | None = None
    embedding_ms: float = 0.0
    retrieval_ms: float = 0.0
    reranking_ms: float | None = None
    generation_ms: float = 0.0
    total_ms: float = 0.0


class AnswerResponse(BaseModel):
    query: str
    transcript: str | None = None
    answer: str
    sources: list[RetrievalResult] = Field(default_factory=list)
    grounded: bool = False
    confidence: float = 0.0
    latency: LatencyBreakdown = Field(default_factory=LatencyBreakdown)
    language: str | None = None


# ── Guardrail ────────────────────────────────────────────────────────────────

class GuardrailResult(BaseModel):
    passed: bool
    reason: str | None = None


# ── Metrics / Analytics ───────────────────────────────────────────────────────

class MetricsResponse(BaseModel):
    total_requests: int = 0
    successful: int = 0
    abstained: int = 0
    guardrail_blocked: int = 0
    avg_latency_ms: float = 0.0
    p50_ms: float = 0.0
    p70_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    p100_ms: float = 0.0
    stage_avg: dict[str, float] = Field(default_factory=dict)


# ── Ingest ───────────────────────────────────────────────────────────────────

class IngestResponse(BaseModel):
    status: str
    chunks_indexed: int
    collection: str
    message: str = ""
