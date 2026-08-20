"""
API integration tests using FastAPI TestClient.
Tests all endpoints with mocked dependencies.
"""
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent))

import os
os.environ.setdefault("SARVAM_API_KEY", "test_key")
os.environ.setdefault("LLM_API_KEY", "test_key")
os.environ.setdefault("QDRANT_URL", "http://localhost:6333")
os.environ.setdefault("ENABLE_GUARDRAILS", "true")


class TestHealthEndpoint:
    def test_health_returns_ok(self):
        with patch("app.services.retrieval.get_qdrant") as mock_qdrant:
            mock_client = AsyncMock()
            mock_collection = MagicMock()
            mock_collection.vectors_count = 100
            mock_client.get_collection = AsyncMock(return_value=mock_collection)
            mock_qdrant.return_value = mock_client

            from app.main import app
            with TestClient(app) as client:
                resp = client.get("/api/health")
                assert resp.status_code == 200
                data = resp.json()
                assert "status" in data


class TestTextQueryEndpoint:
    def test_empty_query_rejected(self):
        from app.main import app
        with TestClient(app) as client:
            resp = client.post("/api/text/query", json={"query": ""})
            # Should be 422 (validation) or 400 (guardrail)
            assert resp.status_code in (400, 422)

    def test_valid_query_structure(self):
        """Test that a valid query returns expected response structure."""
        mock_answer_response = {
            "query": "test",
            "answer": "Test answer [chunk_001].",
            "sources": [
                {"chunk_id": "chunk_001", "text": "Test text.", "score": 0.9}
            ],
            "grounded": True,
            "confidence": 0.9,
            "latency": {
                "embedding_ms": 10.0,
                "retrieval_ms": 15.0,
                "generation_ms": 80.0,
                "total_ms": 105.0,
            },
        }

        # Patch where the name is looked up (app.api.query), not where it's
        # defined (app.pipelines) — query.py does `from app.pipelines import
        # get_orchestrator`, which binds its own local reference that a patch
        # on app.pipelines.get_orchestrator would never intercept.
        with patch("app.api.query.get_orchestrator") as mock_orch:
            from app.models.schemas import AnswerResponse, LatencyBreakdown, RetrievalResult
            mock_instance = AsyncMock()
            mock_instance.run = AsyncMock(return_value=AnswerResponse(
                query="test",
                answer="Test answer [chunk_001].",
                sources=[RetrievalResult(chunk_id="chunk_001", text="Test text.", score=0.9)],
                grounded=True,
                confidence=0.9,
                latency=LatencyBreakdown(
                    embedding_ms=10.0, retrieval_ms=15.0, generation_ms=80.0, total_ms=105.0
                ),
            ))
            mock_orch.return_value = mock_instance

            with patch("app.api.query.get_analytics_store") as mock_store:
                mock_store.return_value = MagicMock()
                mock_store.return_value.record = MagicMock()

                from app.main import app
                with TestClient(app) as client:
                    resp = client.post("/api/text/query", json={"query": "What is ML?"})
                    assert resp.status_code == 200
                    data = resp.json()
                    assert data["answer"] == "Test answer [chunk_001]."
                    assert data["sources"][0]["chunk_id"] == "chunk_001"
                    assert data["latency"]["total_ms"] == 105.0
                    assert data["grounded"] is True


class TestMetricsEndpoint:
    def test_metrics_returns_valid_structure(self):
        with patch("app.core.analytics.get_analytics_store") as mock_store:
            mock_store.return_value.get_metrics.return_value = {
                "total": 10,
                "successful": 8,
                "abstained": 2,
                "guardrail_blocked": 1,
                "avg_latency_ms": 150.0,
                "latency_percentiles": {
                    "p50": 130.0, "p70": 160.0, "p95": 220.0, "p99": 290.0, "p100": 350.0
                },
                "stage_avg_ms": {},
            }
            from app.main import app
            with TestClient(app) as client:
                resp = client.get("/api/metrics")
                assert resp.status_code == 200


class TestRootEndpoint:
    def test_root_returns_name(self):
        from app.main import app
        with TestClient(app) as client:
            resp = client.get("/")
            assert resp.status_code == 200
            data = resp.json()
            assert data.get("name") == "VaaniRAG"
