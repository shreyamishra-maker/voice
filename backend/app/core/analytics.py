"""
Analytics store — JSONL persistence for latency/request metrics.
Survives restarts. Provides percentile computation for /api/analytics.
"""
from __future__ import annotations

import json
import os
import statistics
import threading
import time
from pathlib import Path
from typing import Any


class AnalyticsStore:
    """Thread-safe JSONL-backed analytics store."""

    def __init__(self, path: str) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._buffer: list[dict] = []
        self._counters = {
            "total": 0,
            "successful": 0,
            "abstained": 0,
            "guardrail_blocked": 0,
        }
        self._load()

    def _load(self) -> None:
        """Load existing entries from disk."""
        if not self._path.exists():
            return
        with open(self._path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    self._buffer.append(entry)
                    self._counters["total"] += 1
                    if entry.get("grounded"):
                        self._counters["successful"] += 1
                    elif entry.get("abstained"):
                        self._counters["abstained"] += 1
                    if entry.get("blocked"):
                        self._counters["guardrail_blocked"] += 1
                except json.JSONDecodeError:
                    pass

    def record(
        self,
        *,
        grounded: bool,
        abstained: bool,
        blocked: bool,
        latency: dict[str, float],
    ) -> None:
        entry = {
            "ts": time.time(),
            "grounded": grounded,
            "abstained": abstained,
            "blocked": blocked,
            **{f"lat_{k}": v for k, v in latency.items()},
        }
        with self._lock:
            self._buffer.append(entry)
            self._counters["total"] += 1
            if grounded:
                self._counters["successful"] += 1
            if abstained:
                self._counters["abstained"] += 1
            if blocked:
                self._counters["guardrail_blocked"] += 1
            # Append to JSONL
            with open(self._path, "a") as f:
                f.write(json.dumps(entry) + "\n")

    def _latency_values(self, key: str = "lat_total_ms") -> list[float]:
        with self._lock:
            return [e[key] for e in self._buffer if key in e]

    def get_metrics(self) -> dict[str, Any]:
        with self._lock:
            counters = dict(self._counters)

        values = self._latency_values("lat_total_ms")
        if not values:
            return {**counters, "latency_percentiles": {}}

        values_sorted = sorted(values)
        n = len(values_sorted)

        def pct(p: float) -> float:
            idx = min(int(p / 100 * n), n - 1)
            return round(values_sorted[idx], 1)

        # Stage averages
        stage_avg: dict[str, float] = {}
        for stage in ("embedding", "retrieval", "reranking", "generation", "stt"):
            key = f"lat_{stage}_ms"
            stage_vals = self._latency_values(key)
            if stage_vals:
                stage_avg[f"{stage}_ms"] = round(statistics.mean(stage_vals), 1)

        return {
            **counters,
            "avg_latency_ms": round(statistics.mean(values), 1) if values else 0.0,
            "latency_percentiles": {
                "p50": pct(50),
                "p70": pct(70),
                "p95": pct(95),
                "p99": pct(99),
                "p100": round(values_sorted[-1], 1),
            },
            "stage_avg_ms": stage_avg,
        }


_store: AnalyticsStore | None = None


def get_analytics_store() -> AnalyticsStore:
    global _store
    if _store is None:
        from app.core.config import get_settings
        _store = AnalyticsStore(get_settings().analytics_db_path)
    return _store
