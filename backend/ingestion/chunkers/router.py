"""
Adaptive Chunking Router.

Automatically selects a chunking strategy based on document characteristics:
- Document size
- Number of sentences
- Semantic variation (approximated by unique word ratio)
- Language
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from ingestion.chunkers.recursive import ChunkResult, recursive_chunk
from ingestion.chunkers.parent_child import parent_child_chunk, ParentChildResult


@dataclass
class RoutingDecision:
    strategy: str
    reason: str


def _sentence_count(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?।])\s+", text) if s.strip()])


def _unique_word_ratio(text: str) -> float:
    words = re.findall(r"\b\w+\b", text.lower())
    if not words:
        return 0.0
    return len(set(words)) / len(words)


def decide_strategy(
    text: str,
    language: str = "en",
    force_strategy: str | None = None,
) -> RoutingDecision:
    """Decide the best chunking strategy for a given document."""
    if force_strategy and force_strategy != "auto":
        return RoutingDecision(strategy=force_strategy, reason="forced by config")

    char_len = len(text)
    n_sentences = _sentence_count(text)
    uniq_ratio = _unique_word_ratio(text)

    has_paragraphs = bool(re.search(r"\n{2,}", text))

    if char_len > 3000:
        return RoutingDecision(
            strategy="parent_child",
            reason=f"long document ({char_len} chars) — parent-child for context",
        )

    if has_paragraphs and n_sentences >= 5:
        return RoutingDecision(
            strategy="recursive",
            reason="clear paragraph structure detected",
        )

    if n_sentences >= 8 and uniq_ratio > 0.6:
        return RoutingDecision(
            strategy="semantic",
            reason=f"high semantic variation ({uniq_ratio:.2f}) — semantic boundaries",
        )

    return RoutingDecision(
        strategy="recursive",
        reason="default: recursive chunking",
    )


def chunk_document(
    text: str,
    document_id: str,
    language: str = "en",
    source: str = "MSMARCO-XI",
    title: str = "",
    chunk_size: int = 512,
    overlap: int = 64,
    force_strategy: str | None = None,
    embed_fn=None,
) -> list[ChunkResult]:
    """
    Route document to appropriate chunking strategy.
    Returns a flat list of ChunkResult (children only for parent_child strategy,
    with parent_chunk_id set in metadata for later expansion).

    `embed_fn` is only required for semantic chunking strategy.
    """
    text = text.strip()
    if not text:
        return []

    decision = decide_strategy(text, language, force_strategy)
    strategy = decision.strategy

    if strategy == "parent_child":
        pc_results = parent_child_chunk(
            text=text,
            document_id=document_id,
            language=language,
            source=source,
            parent_size=min(chunk_size * 4, 2000),
            child_size=chunk_size,
            title=title,
        )
        # For indexing: store both parent and children
        # Parent is stored in Qdrant payload but only children are embedded
        all_chunks: list[ChunkResult] = []
        for pc in pc_results:
            # Add parent as a chunk too (so it can be retrieved for context expansion)
            all_chunks.append(pc.parent)
            all_chunks.extend(pc.children)
        return all_chunks

    if strategy == "semantic" and embed_fn is not None:
        from ingestion.chunkers.semantic import semantic_chunk
        return semantic_chunk(
            text=text,
            document_id=document_id,
            embed_fn=embed_fn,
            language=language,
            source=source,
            title=title,
        )

    # Default: recursive
    return recursive_chunk(
        text=text,
        document_id=document_id,
        language=language,
        source=source,
        chunk_size=chunk_size,
        overlap=overlap,
        title=title,
    )
