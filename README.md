# VaaniRAG

Speak. Retrieve. Verify. Answer.

Voice/text question → hybrid (dense + sparse) retrieval over MSMARCO-XI in
Qdrant, cross-encoder reranking → grounded LLM answer with sources,
abstention when confidence is low, and per-stage latency + persistent
analytics.

## Architecture

```
backend/
  app/
    main.py                  FastAPI app, lifespan startup (embedding warm-up)
    api/                     health, query (text + voice), ingest routes
    pipelines/                RAGOrchestrator — the 7-stage pipeline below
    services/
      embeddings/            intfloat/multilingual-e5-small, LRU-cached
      retrieval/              dense (Qdrant HNSW) + sparse (TF-IDF) + RRF fusion
      reranking/              cross-encoder/ms-marco-MiniLM-L-6-v2 (optional)
      llm/                     OpenAI-compatible chat completions, prompt-injection-safe
      guardrails/              input / retrieval / grounding checks
      stt/                     Sarvam AI speech-to-text
    core/                     settings (pydantic-settings), logging, analytics store
    models/                   typed Pydantic schemas for every stage
  ingestion/
    loader.py, indexer.py     MSMARCO-XI → Qdrant
    chunkers/                 recursive / semantic / parent-child, auto-routed
  tests/                      pytest — chunking, guardrails, API (mocked)
  benchmarks/                 percentile latency benchmark across retrieval configs
frontend/                     React 19 + Vite — mic input, sources, latency, analytics dashboard
```

Pipeline (`app/pipelines/__init__.py`):

```
Input Validation → Input Guardrail → Embed Query → Retrieve (dense/sparse/hybrid)
  → Retrieval Guardrail (abstain on low similarity) → Rerank → Generate
  → Grounding Guardrail → Response
```

## Run it

```bash
# Qdrant
docker run -p 6333:6333 qdrant/qdrant

# Backend
cd backend
pip install -r requirements.txt
cp ../.env.example .env   # fill in SARVAM_API_KEY and LLM_API_KEY
python ingestion/indexer.py   # dev mode: 200 passages
uvicorn app.main:app --reload --port 8000

# Frontend
cd frontend
npm install
npm run dev
```

Open http://localhost:5173, click the mic (or type a question), get an
answer with sources, per-stage latency, and a live analytics dashboard.

## API

- `GET /api/health` — Qdrant connectivity check
- `POST /api/text/query` — `{"query": "...", "language": "en", "retrieval_mode": "hybrid", "enable_reranker": true}`
- `POST /api/voice/query` — multipart form, `audio` file field
- `POST /api/ingest` — trigger dataset ingestion in the background
- `GET /api/metrics` — p50/p70/p95/p99/max latency over requests served this run
- `GET /api/analytics` — request totals, abstain/guardrail-block counts, per-stage average latency

## Tests

```bash
cd backend
pytest tests/ -q
```

`test_chunking.py` and `test_guardrails.py` run with no external dependencies.
`test_api.py` mocks the orchestrator, analytics store, and Qdrant client, so
it doesn't need a running Qdrant/LLM/embedding model — but `sentence-transformers`
must be importable (installed via `requirements.txt`).

## Config

All in `.env` — see `.env.example`. Key ones: `RETRIEVAL_MODE` (dense/sparse/hybrid),
`ENABLE_RERANKER`, `CHUNKING_STRATEGY` (auto/recursive/semantic/parent_child),
`TOP_K`, `SIMILARITY_THRESHOLD` (below this, the system abstains instead of
guessing), `CHUNK_SIZE`, `DATASET_SUBSET` (language code for MSMARCO-XI).

## Benchmarking

```bash
cd backend
python benchmarks/benchmark.py --url http://localhost:8000
```

Runs a fixed query set (`benchmarks/queries.json`) across retrieval
configurations (dense-only, hybrid, hybrid+rerank) and prints latency
percentiles as a markdown table.

## Deploy

`backend/Procfile` runs `uvicorn app.main:app`. `frontend/vercel.json` and
`.vercelignore` are set up for a Vercel static deploy; point
`VITE_API_BASE` (see `.env.production.example`) at your deployed backend URL.
