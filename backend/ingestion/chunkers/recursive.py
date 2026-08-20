"""
Strategy A: Recursive Structural Chunking.

Splits on natural boundaries (paragraphs → sentences → tokens),
never splitting mid-sentence unless forced by chunk_size limit.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class ChunkResult:
    text: str
    chunk_id: str
    document_id: str
    language: str
    source: str
    strategy: str
    metadata: dict = field(default_factory=dict)
    parent_chunk_id: str | None = None


def _split_sentences(text: str) -> list[str]:
    """Split on sentence boundaries, preserving the delimiter."""
    return [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text) if s.strip()]


def recursive_chunk(
    text: str,
    document_id: str,
    language: str = "en",
    source: str = "MSMARCO-XI",
    chunk_size: int = 512,
    overlap: int = 64,
    title: str = "",
) -> list[ChunkResult]:
    """
    Recursively split text on: paragraphs → sentences → hard-cut.
    Overlaps are applied at the sentence level by carrying the tail
    of the previous chunk into the next.
    """
    text = text.strip()
    if not text:
        return []

    # Try paragraph split first
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    if len(paragraphs) == 1:
        # Single paragraph: split into sentences
        paragraphs = _split_sentences(text)

    chunks: list[ChunkResult] = []
    current = ""
    chunk_idx = 0

    for para in paragraphs:
        if len(current) + len(para) + 1 <= chunk_size:
            current = f"{current} {para}".strip()
        else:
            if current:
                cid = f"{document_id}_r{chunk_idx}"
                chunks.append(ChunkResult(
                    text=current,
                    chunk_id=cid,
                    document_id=document_id,
                    language=language,
                    source=source,
                    strategy="recursive",
                    metadata={"title": title, "chunk_index": chunk_idx},
                ))
                chunk_idx += 1
                # Carry overlap from tail of previous chunk
                tail = current[-overlap:] if overlap else ""
                current = f"{tail} {para}".strip()
            else:
                # Para itself > chunk_size: hard-cut by tokens
                words = para.split()
                window = chunk_size // 6  # approx chars → words
                for i in range(0, len(words), max(1, window - overlap // 6)):
                    fragment = " ".join(words[i:i + window])
                    cid = f"{document_id}_r{chunk_idx}"
                    chunks.append(ChunkResult(
                        text=fragment,
                        chunk_id=cid,
                        document_id=document_id,
                        language=language,
                        source=source,
                        strategy="recursive",
                        metadata={"title": title, "chunk_index": chunk_idx},
                    ))
                    chunk_idx += 1
                current = ""

    if current:
        cid = f"{document_id}_r{chunk_idx}"
        chunks.append(ChunkResult(
            text=current,
            chunk_id=cid,
            document_id=document_id,
            language=language,
            source=source,
            strategy="recursive",
            metadata={"title": title, "chunk_index": chunk_idx},
        ))

    return chunks
