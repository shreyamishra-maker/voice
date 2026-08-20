// API types for VaaniRAG

export interface Source {
  chunk_id: string;
  text: string;
  score: number;
  rerank_score?: number;
  metadata?: Record<string, unknown>;
}

export interface LatencyBreakdown {
  stt_ms?: number;
  embedding_ms: number;
  retrieval_ms: number;
  reranking_ms?: number;
  generation_ms: number;
  total_ms: number;
}

export interface QueryResult {
  query: string;
  transcript?: string;
  answer: string;
  sources: Source[];
  grounded: boolean;
  confidence: number;
  latency: LatencyBreakdown;
  language?: string;
}

export interface AnalyticsData {
  summary: {
    total_requests: number;
    successful: number;
    abstained: number;
    guardrail_blocked: number;
  };
  latency_ms: {
    p50: number;
    p70: number;
    p95: number;
    p99: number;
    p100: number;
  };
  avg_latency_ms: number;
  stage_avg_ms: Record<string, number>;
}

export type RetrievalMode = "dense" | "sparse" | "hybrid";
export type LoadingStage =
  | "idle"
  | "transcribing"
  | "embedding"
  | "retrieving"
  | "reranking"
  | "generating"
  | "done";
