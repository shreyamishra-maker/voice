"""
VaaniRAG — FastAPI application entry point.
Speak. Retrieve. Verify. Answer.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import health, ingest, query
from app.core.config import get_settings
from app.core.logging import setup_logging

settings = get_settings()
setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm up the embedding model on startup (avoids cold-start latency on first request)
    from app.services.embeddings import get_embedding_provider
    from app.core.logging import get_logger
    log = get_logger("startup")
    log.info("VaaniRAG %s starting up...", settings.app_version)
    try:
        provider = get_embedding_provider()
        # Touch the model to trigger lazy load
        provider._get_model()  # type: ignore[attr-defined]
        log.info("Embedding model warmed up")
    except Exception as exc:
        log.warning("Could not pre-warm embedding model: %s", exc)
    yield
    log.info("VaaniRAG shutting down")


app = FastAPI(
    title="VaaniRAG",
    description="Speak. Retrieve. Verify. Answer. — Voice-Enabled Multilingual RAG System",
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(health.router)
app.include_router(query.router)
app.include_router(ingest.router)


@app.get("/")
async def root():
    return {
        "name": "VaaniRAG",
        "version": settings.app_version,
        "tagline": "Speak. Retrieve. Verify. Answer.",
        "docs": "/docs",
    }
