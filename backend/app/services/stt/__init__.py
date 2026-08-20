"""
STT service — Sarvam AI primary, with abstraction for future providers.
Supports WAV and WebM audio. Auto-retries on transient failures.
"""
from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod

import requests

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.schemas import STTResult

logger = get_logger(__name__)
settings = get_settings()


# ── Provider interface ────────────────────────────────────────────────────────

class STTProvider(ABC):
    @abstractmethod
    async def transcribe(self, audio_bytes: bytes, filename: str) -> STTResult:
        ...


# ── Sarvam implementation ─────────────────────────────────────────────────────

class SarvamSTT(STTProvider):
    """
    Calls Sarvam AI speech-to-text API (saarika:v2).
    Retries up to stt_max_retries on network/server errors.
    """

    def __init__(self) -> None:
        if not settings.sarvam_api_key:
            logger.warning("SARVAM_API_KEY not set — voice queries will fail")

    def _call(self, audio_bytes: bytes, filename: str) -> requests.Response:
        return requests.post(
            settings.sarvam_url,
            headers={"api-subscription-key": settings.sarvam_api_key},
            files={"file": (filename, audio_bytes)},
            data={"model": settings.sarvam_model},
            timeout=settings.stt_timeout_s,
        )

    async def transcribe(self, audio_bytes: bytes, filename: str) -> STTResult:
        if not audio_bytes:
            raise ValueError("Empty audio payload.")
        if len(audio_bytes) > settings.stt_max_audio_bytes:
            raise ValueError(
                f"Audio too large: max {settings.stt_max_audio_bytes // (1024*1024)} MB."
            )
        if not settings.sarvam_api_key:
            raise RuntimeError("SARVAM_API_KEY not configured — see .env.example")

        t0 = time.perf_counter()
        last_err: Exception | None = None

        for attempt in range(settings.stt_max_retries):
            try:
                resp = await asyncio.to_thread(self._call, audio_bytes, filename)
                resp.raise_for_status()
                data = resp.json()
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                logger.info("STT transcribed in %.1f ms (attempt %d)", latency_ms, attempt + 1)
                return STTResult(
                    transcript=data.get("transcript", ""),
                    language=data.get("language_code", "unknown"),
                    confidence=data.get("confidence"),
                    latency_ms=latency_ms,
                )
            except requests.RequestException as exc:
                last_err = exc
                logger.warning("STT attempt %d failed: %s", attempt + 1, exc)
                if attempt < settings.stt_max_retries - 1:
                    await asyncio.sleep(0.5)

        raise RuntimeError(f"Sarvam STT failed after {settings.stt_max_retries} attempts: {last_err}")


# ── Factory / singleton ───────────────────────────────────────────────────────

_provider: STTProvider | None = None


def get_stt_provider() -> STTProvider:
    global _provider
    if _provider is None:
        _provider = SarvamSTT()
    return _provider


async def transcribe(audio_bytes: bytes, filename: str = "audio.webm") -> STTResult:
    """Convenience wrapper used by API routers."""
    return await get_stt_provider().transcribe(audio_bytes, filename)
