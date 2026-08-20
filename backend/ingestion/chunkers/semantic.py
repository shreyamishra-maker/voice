"""
Strategy B: Semantic Chunking.

Splits documents at points of high semantic dissimilarity between adjacent
sentences. Embeddings are computed in a batch; cosine similarity identifies
topic boundaries.
"""
from __future__ import annotations

import re

import numpy as np

from ingestion.chunkers.recursive import ChunkResult


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text) if s.strip()]


def semantic_chunk(
    text: str,
    document_id: str,
    embed_fn,           # sync callable: list[str] -> np.ndarray (n, dim)
    language: str = "en",
    source: str = "MSMARCO-XI",
    similarity_threshold: float = 0.75,
    min_chunk_sentences: int = 2,
    title: str = "",
) -> list[ChunkResult]:
    """
    Groups sentences by semantic similarity. A new chunk starts when
    consecutive-sentence similarity drops below `similarity_threshold`.

    `embed_fn` must be a synchronous function accepting list[str] and
    returning a numpy array of shape (N, dim).
    """
    sentences = _split_sentences(text)
    if len(sentences) <= min_chunk_sentences:
        return [ChunkResult(
            text=text.strip(),
            chunk_id=f"{document_id}_s0",
            document_id=document_id,
            language=language,
            source=source,
            strategy="semantic",
            metadata={"title": title},
        )]

    vecs = embed_fn([f"passage: {s}" for s in sentences])  # (N, dim)

    # Compute pairwise adjacent similarities
    sims = [_cosine_sim(vecs[i], vecs[i + 1]) for i in range(len(vecs) - 1)]

    chunks: list[ChunkResult] = []
    current_sentences: list[str] = [sentences[0]]
    chunk_idx = 0

    for i, sim in enumerate(sims):
        next_sent = sentences[i + 1]
        if sim >= similarity_threshold or len(current_sentences) < min_chunk_sentences:
            current_sentences.append(next_sent)
        else:
            # Boundary: flush current chunk
            cid = f"{document_id}_s{chunk_idx}"
            chunks.append(ChunkResult(
                text=" ".join(current_sentences),
                chunk_id=cid,
                document_id=document_id,
                language=language,
                source=source,
                strategy="semantic",
                metadata={
                    "title": title,
                    "boundary_sim": round(sim, 4),
                    "chunk_index": chunk_idx,
                },
            ))
            chunk_idx += 1
            current_sentences = [next_sent]

    if current_sentences:
        cid = f"{document_id}_s{chunk_idx}"
        chunks.append(ChunkResult(
            text=" ".join(current_sentences),
            chunk_id=cid,
            document_id=document_id,
            language=language,
            source=source,
            strategy="semantic",
            metadata={"title": title, "chunk_index": chunk_idx},
        ))

    return chunks
