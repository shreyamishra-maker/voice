"""
Strategy C: Parent-Child Chunking.

Creates large parent chunks (1500–3000 chars) and smaller child chunks
(200–500 chars). Child chunks are embedded and retrieved; parent context
is passed to the LLM for richer generation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ingestion.chunkers.recursive import ChunkResult


@dataclass
class ParentChildResult:
    parent: ChunkResult
    children: list[ChunkResult] = field(default_factory=list)


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text) if s.strip()]


def _pack_sentences(sentences: list[str], max_chars: int) -> list[str]:
    """Pack sentences into windows of max_chars."""
    chunks, current = [], ""
    for sent in sentences:
        if len(current) + len(sent) + 1 <= max_chars:
            current = f"{current} {sent}".strip()
        else:
            if current:
                chunks.append(current)
            current = sent
    if current:
        chunks.append(current)
    return chunks


def parent_child_chunk(
    text: str,
    document_id: str,
    language: str = "en",
    source: str = "MSMARCO-XI",
    parent_size: int = 2000,
    child_size: int = 400,
    title: str = "",
) -> list[ParentChildResult]:
    """
    Build parent→child hierarchy.
    Returns a list of ParentChildResult, each with one parent and N children.
    Only children are embedded; parent text is stored in payload for retrieval expansion.
    """
    text = text.strip()
    if not text:
        return []

    sentences = _split_sentences(text)
    parent_texts = _pack_sentences(sentences, parent_size)

    results: list[ParentChildResult] = []
    for p_idx, p_text in enumerate(parent_texts):
        parent_id = f"{document_id}_parent_{p_idx}"
        parent = ChunkResult(
            text=p_text,
            chunk_id=parent_id,
            document_id=document_id,
            language=language,
            source=source,
            strategy="parent_child",
            metadata={
                "title": title,
                "chunk_type": "parent",
                "parent_index": p_idx,
            },
        )

        child_texts = _pack_sentences(_split_sentences(p_text), child_size)
        children: list[ChunkResult] = []
        for c_idx, c_text in enumerate(child_texts):
            child_id = f"{document_id}_child_{p_idx}_{c_idx}"
            children.append(ChunkResult(
                text=c_text,
                chunk_id=child_id,
                document_id=document_id,
                language=language,
                source=source,
                strategy="parent_child",
                metadata={
                    "title": title,
                    "chunk_type": "child",
                    "parent_chunk_id": parent_id,
                    "parent_index": p_idx,
                    "child_index": c_idx,
                },
                parent_chunk_id=parent_id,
            ))

        results.append(ParentChildResult(parent=parent, children=children))

    return results
