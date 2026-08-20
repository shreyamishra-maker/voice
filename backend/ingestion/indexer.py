"""
Qdrant indexer — ingests MSMARCO-XI into the vector database.

Run:
    python ingestion/indexer.py                 # dev mode (200 records)
    DEV_MODE=false python ingestion/indexer.py  # full subset

Features:
- Creates collection with HNSW indexing if not exists
- Payload indexing for fast metadata filtering
- Batch upserts for throughput
- Adaptive chunking router
- Embeds children only for parent-child strategy
"""
from __future__ import annotations

import asyncio
import os
import sys
import uuid
from pathlib import Path

# Allow importing from project root when run directly
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    HnswConfigDiff,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)
from sentence_transformers import SentenceTransformer

load_dotenv()

COLLECTION = os.getenv("QDRANT_COLLECTION", "msmarco_chunks")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 512))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 64))
DATASET_LANG = os.getenv("DATASET_SUBSET", "hi")
DEV_MODE = os.getenv("DEV_MODE", "true").lower() == "true"
DEV_SAMPLE_SIZE = int(os.getenv("DEV_SAMPLE_SIZE", 200))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", 32))
VECTOR_SIZE = 384  # multilingual-e5-small
CHUNKING_STRATEGY = os.getenv("CHUNKING_STRATEGY", "auto")
UPSERT_BATCH = 256


def _ensure_collection(client: QdrantClient) -> None:
    if client.collection_exists(COLLECTION):
        return
    print(f"Creating collection '{COLLECTION}' with HNSW indexing…")
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        hnsw_config=HnswConfigDiff(m=16, ef_construct=100),
    )
    # Index payload fields for fast metadata filtering
    for field, schema in [
        ("language", PayloadSchemaType.KEYWORD),
        ("document_id", PayloadSchemaType.KEYWORD),
        ("strategy", PayloadSchemaType.KEYWORD),
        ("chunk_type", PayloadSchemaType.KEYWORD),
    ]:
        try:
            client.create_payload_index(
                collection_name=COLLECTION,
                field_name=field,
                field_schema=schema,
            )
        except Exception:
            pass  # Index may already exist


async def main() -> None:
    from ingestion.loader import load_records
    from ingestion.chunkers.router import chunk_document

    print(f"Connecting to Qdrant at {QDRANT_URL}…")
    client = QdrantClient(url=QDRANT_URL)
    _ensure_collection(client)

    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    def embed_fn(texts: list[str]):
        return model.encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True)

    points: list[PointStruct] = []
    total_records = 0
    total_chunks = 0

    for record in load_records(
        lang=DATASET_LANG,
        dev_mode=DEV_MODE,
        dev_sample_size=DEV_SAMPLE_SIZE,
    ):
        total_records += 1
        chunks = chunk_document(
            text=record["text"],
            document_id=record["document_id"],
            language=record["language"],
            source="MSMARCO-XI",
            title=record.get("title", ""),
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP,
            force_strategy=CHUNKING_STRATEGY if CHUNKING_STRATEGY != "auto" else None,
            embed_fn=embed_fn if CHUNKING_STRATEGY == "semantic" else None,
        )

        if not chunks:
            continue

        # Batch embed all chunk texts
        texts = [c.text for c in chunks]
        prefixed = [f"passage: {t}" for t in texts]
        vectors = embed_fn(prefixed)

        for chunk, vec in zip(chunks, vectors):
            payload = {
                "chunk_text": chunk.text,
                "document_id": chunk.document_id,
                "chunk_id": chunk.chunk_id,
                "language": chunk.language,
                "source": chunk.source,
                "strategy": chunk.strategy,
                "title": chunk.metadata.get("title", ""),
            }
            if chunk.parent_chunk_id:
                payload["parent_chunk_id"] = chunk.parent_chunk_id
            if "chunk_type" in chunk.metadata:
                payload["chunk_type"] = chunk.metadata["chunk_type"]

            points.append(PointStruct(
                id=str(uuid.uuid4()),
                vector=vec.tolist(),
                payload=payload,
            ))

        if len(points) >= UPSERT_BATCH:
            client.upsert(collection_name=COLLECTION, points=points)
            total_chunks += len(points)
            print(f"  Upserted {total_chunks} chunks so far…")
            points = []

    if points:
        client.upsert(collection_name=COLLECTION, points=points)
        total_chunks += len(points)

    count = client.count(COLLECTION).count
    print(
        f"\n✓ Ingestion complete: {total_records} records → {total_chunks} chunks "
        f"({count} total in '{COLLECTION}', dev_mode={DEV_MODE})"
    )


if __name__ == "__main__":
    asyncio.run(main())
