"""
VaaniRAG Benchmark Suite.

Tests multiple retrieval configurations and measures real latency percentiles.
Results are saved to benchmarks/results/ as JSON and printed as a markdown table.

Usage:
    python benchmarks/benchmark.py --url http://localhost:8000
    python benchmarks/benchmark.py --url http://localhost:8000 --queries benchmarks/queries.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent.parent))

CONFIGURATIONS = [
    {
        "name": "Dense Only",
        "params": {"retrieval_mode": "dense", "enable_reranker": False},
    },
    {
        "name": "Hybrid (RRF)",
        "params": {"retrieval_mode": "hybrid", "enable_reranker": False},
    },
    {
        "name": "Hybrid + Reranker",
        "params": {"retrieval_mode": "hybrid", "enable_reranker": True},
    },
    {
        "name": "Dense + Reranker",
        "params": {"retrieval_mode": "dense", "enable_reranker": True},
    },
]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    idx = min(int(math.ceil(p / 100 * n)) - 1, n - 1)
    return round(sorted_vals[max(0, idx)], 1)


def compute_stats(latencies: list[float]) -> dict:
    if not latencies:
        return {"p50": 0, "p70": 0, "p95": 0, "p99": 0, "p100": 0, "avg": 0, "count": 0}
    return {
        "p50": percentile(latencies, 50),
        "p70": percentile(latencies, 70),
        "p95": percentile(latencies, 95),
        "p99": percentile(latencies, 99),
        "p100": percentile(latencies, 100),
        "avg": round(sum(latencies) / len(latencies), 1),
        "count": len(latencies),
    }


async def run_query(
    client: httpx.AsyncClient,
    base_url: str,
    query: str,
    language: str,
    params: dict,
    timeout: float = 30.0,
) -> float | None:
    """Returns total_ms latency or None on error."""
    try:
        payload = {"query": query, "language": language, **params}
        resp = await client.post(
            f"{base_url}/api/text/query",
            json=payload,
            timeout=timeout,
        )
        if resp.status_code == 200:
            data = resp.json()
            return data.get("latency", {}).get("total_ms")
        elif resp.status_code == 400:
            # Abstained — still a valid response, record as ~0 retrieval latency
            return None
        else:
            print(f"  ⚠ HTTP {resp.status_code}: {resp.text[:100]}")
            return None
    except Exception as exc:
        print(f"  ✗ Error: {exc}")
        return None


async def benchmark_configuration(
    client: httpx.AsyncClient,
    base_url: str,
    config: dict,
    queries: list[dict],
    concurrency: int = 5,
) -> dict:
    name = config["name"]
    params = config["params"]
    print(f"\n{'='*60}")
    print(f"  Config: {name}")
    print(f"  Params: {params}")
    print(f"{'='*60}")

    latencies: list[float] = []
    errors = 0
    abstained = 0

    sem = asyncio.Semaphore(concurrency)

    async def run_one(q: dict) -> None:
        async with sem:
            lat = await run_query(
                client, base_url, q["query"], q.get("language", "en"), params
            )
            if lat is None:
                abstained += 1
            else:
                latencies.append(lat)
            print(f"  [{len(latencies)+abstained}/{len(queries)}] "
                  f"{'abstained' if lat is None else f'{lat:.0f}ms'}", end="\r")

    tasks = [run_one(q) for q in queries]
    await asyncio.gather(*tasks)
    print()  # newline after \r

    stats = compute_stats(latencies)
    stats["abstained"] = abstained
    stats["errors"] = errors
    print(f"  Results: {stats}")
    return {"config": name, **stats}


async def main(base_url: str, queries_path: str, concurrency: int) -> None:
    # Load queries
    with open(queries_path) as f:
        queries = json.load(f)
    print(f"Loaded {len(queries)} queries from {queries_path}")

    # Verify server is up
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.get(f"{base_url}/api/health", timeout=5.0)
            resp.raise_for_status()
            print(f"✓ Server is up at {base_url}")
        except Exception as exc:
            print(f"✗ Cannot reach server at {base_url}: {exc}")
            sys.exit(1)

    results = []
    async with httpx.AsyncClient() as client:
        for config in CONFIGURATIONS:
            result = await benchmark_configuration(
                client, base_url, config, queries, concurrency
            )
            results.append(result)

    # Print markdown table
    print("\n\n## Benchmark Results\n")
    print(f"| Configuration | P50 | P70 | P95 | P99 | P100 | Avg | Count |")
    print(f"|{'-'*15}|{'-'*6}|{'-'*6}|{'-'*6}|{'-'*6}|{'-'*6}|{'-'*6}|{'-'*7}|")
    for r in results:
        print(
            f"| {r['config']:<13} "
            f"| {r['p50']:>4}ms "
            f"| {r['p70']:>4}ms "
            f"| {r['p95']:>4}ms "
            f"| {r['p99']:>4}ms "
            f"| {r['p100']:>4}ms "
            f"| {r['avg']:>4}ms "
            f"| {r['count']:>5} |"
        )

    # Save results
    results_dir = Path("benchmarks/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    out_path = results_dir / f"benchmark_{ts}.json"
    with open(out_path, "w") as f:
        json.dump({"queries": len(queries), "results": results}, f, indent=2)
    print(f"\n✓ Results saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VaaniRAG Benchmark Suite")
    parser.add_argument("--url", default="http://localhost:8000", help="Backend URL")
    parser.add_argument(
        "--queries",
        default="benchmarks/queries.json",
        help="Path to queries JSON file",
    )
    parser.add_argument(
        "--concurrency", type=int, default=5, help="Concurrent requests"
    )
    args = parser.parse_args()
    asyncio.run(main(args.url, args.queries, args.concurrency))
