"""
Health, metrics, and analytics API routes.
"""
from __future__ import annotations

from fastapi import APIRouter

from app.core.analytics import get_analytics_store
from app.services.retrieval import health_check as qdrant_health

router = APIRouter(prefix="/api", tags=["ops"])


@router.get("/health")
async def health():
    """Basic health check — always fast."""
    qdrant_status = await qdrant_health()
    return {
        "status": "ok" if qdrant_status.get("qdrant") == "ok" else "degraded",
        "qdrant": qdrant_status,
    }


@router.get("/metrics")
async def metrics():
    """Live percentile metrics over all requests served this session."""
    store = get_analytics_store()
    return store.get_metrics()


@router.get("/analytics")
async def analytics():
    """Detailed analytics including stage-level averages."""
    store = get_analytics_store()
    data = store.get_metrics()
    return {
        "summary": {
            "total_requests": data.get("total", 0),
            "successful": data.get("successful", 0),
            "abstained": data.get("abstained", 0),
            "guardrail_blocked": data.get("guardrail_blocked", 0),
        },
        "latency_ms": data.get("latency_percentiles", {}),
        "avg_latency_ms": data.get("avg_latency_ms", 0),
        "stage_avg_ms": data.get("stage_avg_ms", {}),
    }
