"""
Tests for all chunking strategies and the adaptive router.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from ingestion.chunkers.recursive import recursive_chunk
from ingestion.chunkers.parent_child import parent_child_chunk
from ingestion.chunkers.router import decide_strategy, chunk_document


# ── Recursive Chunker ─────────────────────────────────────────────────────────

class TestRecursiveChunker:
    SAMPLE = "Sentence one. Sentence two. Sentence three. " * 30

    def test_produces_multiple_chunks(self):
        chunks = recursive_chunk(self.SAMPLE, "doc1", chunk_size=200, overlap=30)
        assert len(chunks) > 1

    def test_chunk_sizes_are_bounded(self):
        chunks = recursive_chunk(self.SAMPLE, "doc1", chunk_size=200, overlap=30)
        # Allow some slack for overlap
        for c in chunks:
            assert len(c.text) <= 400, f"Chunk too large: {len(c.text)}"

    def test_empty_text_returns_empty(self):
        assert recursive_chunk("", "doc1") == []
        assert recursive_chunk("   ", "doc1") == []

    def test_chunk_ids_are_unique(self):
        chunks = recursive_chunk(self.SAMPLE, "doc1", chunk_size=200, overlap=30)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids)), "Chunk IDs must be unique"

    def test_chunk_metadata_preserved(self):
        chunks = recursive_chunk(
            self.SAMPLE, "doc42", language="hi", title="Test Title", chunk_size=200
        )
        for c in chunks:
            assert c.document_id == "doc42"
            assert c.language == "hi"
            assert c.strategy == "recursive"
            assert c.metadata.get("title") == "Test Title"

    def test_single_sentence_document(self):
        chunks = recursive_chunk("Short sentence.", "doc1", chunk_size=200)
        assert len(chunks) == 1
        assert chunks[0].text == "Short sentence."


# ── Parent-Child Chunker ──────────────────────────────────────────────────────

class TestParentChildChunker:
    LONG_TEXT = "The quick brown fox jumps over the lazy dog. " * 100

    def test_produces_parent_child_pairs(self):
        results = parent_child_chunk(
            self.LONG_TEXT, "doc1", parent_size=500, child_size=100
        )
        assert len(results) >= 1
        for pc in results:
            assert pc.parent is not None
            assert len(pc.children) >= 1

    def test_child_references_parent(self):
        results = parent_child_chunk(
            self.LONG_TEXT, "doc1", parent_size=500, child_size=100
        )
        for pc in results:
            for child in pc.children:
                assert child.parent_chunk_id == pc.parent.chunk_id

    def test_child_smaller_than_parent(self):
        results = parent_child_chunk(
            self.LONG_TEXT, "doc1", parent_size=800, child_size=200
        )
        for pc in results:
            assert len(pc.parent.text) >= len(max(pc.children, key=lambda c: len(c.text)).text)

    def test_chunk_type_metadata(self):
        results = parent_child_chunk(self.LONG_TEXT, "doc1")
        for pc in results:
            assert pc.parent.metadata.get("chunk_type") == "parent"
            for child in pc.children:
                assert child.metadata.get("chunk_type") == "child"

    def test_empty_text(self):
        assert parent_child_chunk("", "doc1") == []


# ── Adaptive Router ───────────────────────────────────────────────────────────

class TestChunkingRouter:
    def test_short_text_uses_recursive(self):
        short = "Hello world. This is a short text."
        decision = decide_strategy(short)
        assert decision.strategy in ("recursive", "semantic")

    def test_long_text_uses_parent_child(self):
        long = "A sentence here. " * 300  # ~5000 chars
        decision = decide_strategy(long)
        assert decision.strategy == "parent_child"

    def test_force_strategy_overrides(self):
        long = "A sentence here. " * 300
        decision = decide_strategy(long, force_strategy="recursive")
        assert decision.strategy == "recursive"

    def test_chunk_document_returns_chunk_results(self):
        text = "Machine learning is a subset of artificial intelligence. " * 10
        chunks = chunk_document(text, "doc1", force_strategy="recursive")
        assert len(chunks) >= 1
        for c in chunks:
            assert c.text
            assert c.chunk_id

    def test_parent_child_strategy_returns_both(self):
        text = "Deep learning uses neural networks. " * 100
        chunks = chunk_document(text, "doc1", force_strategy="parent_child")
        parent_chunks = [c for c in chunks if c.metadata.get("chunk_type") == "parent"]
        child_chunks = [c for c in chunks if c.metadata.get("chunk_type") == "child"]
        assert len(parent_chunks) >= 1
        assert len(child_chunks) >= 1
