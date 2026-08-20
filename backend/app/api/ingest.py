"""
Ingest API route — triggers dataset ingestion from the backend.
Runs the ingestion pipeline asynchronously and returns a status.
"""
from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, HTTPException

from app.core.logging import get_logger
from app.models.schemas import IngestResponse

router = APIRouter(prefix="/api", tags=["ingest"])
logger = get_logger(__name__)

_ingest_running = False


async def _run_ingestion():
    global _ingest_running
    _ingest_running = True
    try:
        import asyncio
        import subprocess
        import sys
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "ingestion/indexer.py",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        stdout, _ = await proc.communicate()
        logger.info("Ingestion completed:\n%s", stdout.decode())
    except Exception as exc:
        logger.error("Ingestion failed: %s", exc)
    finally:
        _ingest_running = False


@router.post("/ingest", response_model=IngestResponse)
async def trigger_ingest(background_tasks: BackgroundTasks) -> IngestResponse:
    """Trigger dataset ingestion in the background."""
    global _ingest_running
    if _ingest_running:
        raise HTTPException(status_code=409, detail="Ingestion already running.")
    background_tasks.add_task(_run_ingestion)
    return IngestResponse(
        status="started",
        chunks_indexed=0,
        collection="msmarco_chunks",
        message="Ingestion started in background. Check /api/health for Qdrant vector count.",
    )
