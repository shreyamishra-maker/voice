"""
VaaniRAG — Core configuration using pydantic-settings.
All values can be overridden by environment variables or a .env file.
"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ── App ─────────────────────────────────────────────────────────────────
    app_name: str = "VaaniRAG"
    app_version: str = "1.0.0"
    debug: bool = False
    log_level: str = "INFO"

    # ── CORS ─────────────────────────────────────────────────────────────────
    cors_origins: list[str] = ["*"]

    # ── Sarvam STT ──────────────────────────────────────────────────────────
    sarvam_api_key: str = ""
    sarvam_url: str = "https://api.sarvam.ai/speech-to-text"
    sarvam_model: str = "saarika:v2"
    stt_timeout_s: int = 15
    stt_max_retries: int = 2
    stt_max_audio_bytes: int = 10 * 1024 * 1024  # 10 MB

    # ── LLM ─────────────────────────────────────────────────────────────────
    llm_api_key: str = ""
    llm_api_url: str = "https://api.openai.com/v1/chat/completions"
    llm_model: str = "gpt-4o-mini"
    llm_timeout_s: int = 30
    llm_temperature: float = 0.2
    llm_max_retries: int = 2

    # ── Qdrant ───────────────────────────────────────────────────────────────
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "msmarco_chunks"
    vector_size: int = 384  # multilingual-e5-small

    # ── Embeddings ───────────────────────────────────────────────────────────
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_batch_size: int = 32

    # ── Retrieval ────────────────────────────────────────────────────────────
    top_k: int = 20
    rerank_top_k: int = 5
    similarity_threshold: float = 0.50
    retrieval_mode: str = "hybrid"   # dense | sparse | hybrid
    rrf_k: int = 60

    # ── Reranker ─────────────────────────────────────────────────────────────
    enable_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ── Chunking ─────────────────────────────────────────────────────────────
    chunk_size: int = 512
    chunk_overlap: int = 64
    chunking_strategy: str = "auto"  # auto | recursive | semantic | parent_child

    # ── Guardrails ───────────────────────────────────────────────────────────
    enable_guardrails: bool = True
    max_query_len: int = 1000
    grounding_min_score: float = 0.30

    # ── Ingestion ────────────────────────────────────────────────────────────
    dataset_subset: str = "hi"
    dev_mode: bool = True
    dev_sample_size: int = 200

    # ── Analytics ────────────────────────────────────────────────────────────
    analytics_db_path: str = "data/analytics.jsonl"


@lru_cache
def get_settings() -> Settings:
    return Settings()
