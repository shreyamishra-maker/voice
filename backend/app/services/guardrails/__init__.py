"""
Guardrails — input, retrieval, and grounding layers.

Input guardrail:   Empty, too-long, injection patterns, off-topic.
Retrieval guardrail: Low similarity score → abstain.
Grounding guardrail: Check answer mentions at least one source chunk.
"""
from __future__ import annotations

import re

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.schemas import GuardrailResult, RetrievalResult

logger = get_logger(__name__)
settings = get_settings()

# Patterns that suggest prompt injection from malicious queries
_INJECTION_PATTERNS = [
    r"ignore\s+(previous|all|above)\s+instructions?",
    r"system\s*prompt",
    r"you\s+are\s+now",
    r"pretend\s+you\s+are",
    r"act\s+as\s+(a\s+)?(?!VaaniRAG)",
    r"disregard\s+(the\s+)?rules?",
    r"do\s+not\s+follow",
]

_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


# ── Input Guardrail ───────────────────────────────────────────────────────────

def check_input(query: str) -> GuardrailResult:
    """Validates the user's raw query before any processing."""
    query = (query or "").strip()
    if not query:
        return GuardrailResult(passed=False, reason="Empty query.")

    if len(query) > settings.max_query_len:
        return GuardrailResult(
            passed=False,
            reason=f"Query too long (max {settings.max_query_len} chars).",
        )

    if _INJECTION_RE.search(query):
        logger.warning("Potential prompt injection detected in query")
        return GuardrailResult(
            passed=False,
            reason="The query contains patterns that cannot be processed.",
        )

    return GuardrailResult(passed=True)


# ── Retrieval Guardrail ───────────────────────────────────────────────────────

def check_retrieval(results: list[RetrievalResult]) -> GuardrailResult:
    """Ensure at least one result exceeds similarity threshold."""
    if not results:
        return GuardrailResult(
            passed=False,
            reason="No relevant information was found in the knowledge base.",
        )

    best_score = max(r.score for r in results)
    if best_score < settings.similarity_threshold:
        return GuardrailResult(
            passed=False,
            reason=(
                f"Retrieved results have low confidence ({best_score:.2f} < "
                f"{settings.similarity_threshold}). Cannot provide a reliable answer."
            ),
        )

    return GuardrailResult(passed=True)


# ── Grounding Guardrail ───────────────────────────────────────────────────────

def check_grounding(answer: str, sources: list[RetrievalResult]) -> GuardrailResult:
    """
    Simple grounding check: verify the answer mentions at least one chunk ID
    or shares significant n-gram overlap with source text.
    """
    if not sources:
        return GuardrailResult(passed=False, reason="No sources to ground against.")

    # Check if any chunk_id is cited in the answer
    for s in sources:
        if s.chunk_id in answer:
            return GuardrailResult(passed=True)

    # Fallback: check word overlap with top source
    top_text = sources[0].text.lower()
    answer_words = set(re.findall(r"\b\w{4,}\b", answer.lower()))
    source_words = set(re.findall(r"\b\w{4,}\b", top_text))
    if not source_words:
        return GuardrailResult(passed=True)  # can't check

    overlap = len(answer_words & source_words) / len(source_words)
    if overlap >= settings.grounding_min_score:
        return GuardrailResult(passed=True)

    logger.warning("Low grounding overlap: %.2f", overlap)
    return GuardrailResult(
        passed=False,
        reason="The generated answer does not appear to be sufficiently grounded in retrieved context.",
    )
