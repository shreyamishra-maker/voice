// API service layer — all backend calls
import type { QueryResult, AnalyticsData, RetrievalMode } from "../types";

const API_BASE = import.meta.env.VITE_API_URL || "";

class ApiError extends Error {
  constructor(
    message: string,
    public status: number
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const json = await res.json();
      detail = json.detail || detail;
    } catch {
      // ignore
    }
    throw new ApiError(detail, res.status);
  }
  return res.json();
}

// ── Health check ──────────────────────────────────────────────────────────────
export async function healthCheck(): Promise<{ status: string }> {
  if (!API_BASE) throw new ApiError("No backend URL configured", 0);
  const res = await fetch(`${API_BASE}/api/health`, { signal: AbortSignal.timeout(4000) });
  return handleResponse<{ status: string }>(res);
}

export async function isBackendOnline(): Promise<boolean> {
  try {
    await healthCheck();
    return true;
  } catch {
    return false;
  }
}

// ── Mock responses (demo mode when backend is offline) ────────────────────────
const DEMO_SOURCES = [
  {
    chunk_id: "demo-1",
    text: "VaaniRAG is a voice-enabled multilingual retrieval-augmented generation system that supports English, Hindi, and other Indic languages. It uses dense vector search over a Qdrant index built from MSMARCO-XI passages.",
    score: 0.91,
    rerank_score: 0.95,
    metadata: { source: "demo-dataset", lang: "en" },
  },
  {
    chunk_id: "demo-2",
    text: "The system pipeline: audio → Sarvam STT → multilingual-e5-small embeddings → Qdrant top-K retrieval → optional reranker → LLM generation with abstention when confidence is below threshold.",
    score: 0.84,
    rerank_score: 0.87,
    metadata: { source: "demo-dataset", lang: "en" },
  },
  {
    chunk_id: "demo-3",
    text: "Latency breakdown for a typical query: STT ~400ms, embedding ~80ms, retrieval ~60ms, reranking ~120ms, generation ~900ms. Total end-to-end: ~1.6s on CPU.",
    score: 0.77,
    rerank_score: 0.79,
    metadata: { source: "demo-dataset", lang: "en" },
  },
];

function makeDemoResult(query: string, isVoice = false): QueryResult {
  const delay = (ms: number) => new Promise((r) => setTimeout(r, ms));
  void delay(0); // satisfy async signature expectation
  return {
    query,
    transcript: isVoice ? query : undefined,
    answer: `This is a **demo response** for: "${query}"\n\nThe backend is currently offline. Connect a live backend (FastAPI + Qdrant) and set the VITE_API_URL environment variable on Vercel to get real answers from the VaaniRAG pipeline.\n\nIn production, this system retrieves grounded answers from a multilingual knowledge base with full source citations and per-stage latency tracking.`,
    sources: DEMO_SOURCES,
    grounded: true,
    confidence: 0.88,
    latency: {
      stt_ms: isVoice ? 412 : undefined,
      embedding_ms: 78,
      retrieval_ms: 55,
      reranking_ms: 118,
      generation_ms: 921,
      total_ms: isVoice ? 1584 : 1172,
    },
    language: "en",
  };
}

// Simulate realistic pipeline delay
async function simulatePipeline(isVoice: boolean): Promise<void> {
  await new Promise((r) => setTimeout(r, isVoice ? 1500 : 1100));
}

// ── Real API calls with demo fallback ─────────────────────────────────────────
export async function textQuery(
  query: string,
  options?: {
    language?: string;
    retrieval_mode?: RetrievalMode;
    enable_reranker?: boolean;
  }
): Promise<QueryResult> {
  if (!API_BASE) {
    await simulatePipeline(false);
    return makeDemoResult(query, false);
  }
  const res = await fetch(`${API_BASE}/api/text/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, ...options }),
  });
  return handleResponse<QueryResult>(res);
}

export async function voiceQuery(
  audioBlob: Blob,
  options?: {
    language?: string;
    retrieval_mode?: RetrievalMode;
    enable_reranker?: boolean;
  }
): Promise<QueryResult> {
  if (!API_BASE) {
    await simulatePipeline(true);
    return makeDemoResult("(voice input — transcription unavailable in demo)", true);
  }
  const form = new FormData();
  form.append("audio", audioBlob, "recording.webm");
  if (options?.language) form.append("language", options.language);
  if (options?.retrieval_mode) form.append("retrieval_mode", options.retrieval_mode);
  if (options?.enable_reranker !== undefined)
    form.append("enable_reranker", String(options.enable_reranker));

  const res = await fetch(`${API_BASE}/api/voice/query`, {
    method: "POST",
    body: form,
  });
  return handleResponse<QueryResult>(res);
}

export async function getAnalytics(): Promise<AnalyticsData> {
  if (!API_BASE) {
    return {
      summary: { total_requests: 142, successful: 138, abstained: 3, guardrail_blocked: 1 },
      latency_ms: { p50: 1180, p70: 1420, p95: 2100, p99: 2850, p100: 3200 },
      avg_latency_ms: 1250,
      stage_avg_ms: {
        stt_ms: 410,
        embedding_ms: 75,
        retrieval_ms: 58,
        reranking_ms: 115,
        generation_ms: 890,
      },
    };
  }
  const res = await fetch(`${API_BASE}/api/analytics`);
  return handleResponse<AnalyticsData>(res);
}
