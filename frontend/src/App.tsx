import { useState, useCallback, useEffect } from "react";
import { useRecorder } from "./hooks/useRecorder";
import { textQuery, voiceQuery, isBackendOnline } from "./services/api";
import { LatencyPanel } from "./components/LatencyPanel";
import { SourcesPanel } from "./components/SourcesPanel";
import { AnalyticsDashboard } from "./components/AnalyticsDashboard";
import type { QueryResult, RetrievalMode, LoadingStage } from "./types";

const STAGES: { key: LoadingStage; label: string }[] = [
  { key: "transcribing", label: "Transcribing audio…" },
  { key: "embedding", label: "Embedding query…" },
  { key: "retrieving", label: "Retrieving context…" },
  { key: "reranking", label: "Reranking results…" },
  { key: "generating", label: "Generating answer…" },
];

export default function App() {
  const [textInput, setTextInput] = useState("");
  const [result, setResult] = useState<QueryResult | null>(null);
  const [stage, setStage] = useState<LoadingStage>("idle");
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<"query" | "analytics">("query");
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);

  // Config options
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("hybrid");
  const [enableReranker, setEnableReranker] = useState(true);
  const [showConfig, setShowConfig] = useState(false);

  // Check backend health on mount
  useEffect(() => {
    isBackendOnline().then(setBackendOnline);
  }, []);

  const { isRecording, startRecording, stopRecording, audioLevel, error: recError } =
    useRecorder();

  const runQuery = useCallback(
    async (fn: () => Promise<QueryResult>) => {
      setError(null);
      setResult(null);
      setStage("embedding");
      try {
        const res = await fn();
        setResult(res);
        setStage("done");
      } catch (e) {
        setError(e instanceof Error ? e.message : "Something went wrong");
        setStage("idle");
      }
    },
    []
  );

  const handleTextSubmit = useCallback(() => {
    const q = textInput.trim();
    if (!q) return;
    runQuery(() =>
      textQuery(q, {
        retrieval_mode: retrievalMode,
        enable_reranker: enableReranker,
      })
    );
  }, [textInput, retrievalMode, enableReranker, runQuery]);

  const handleMic = useCallback(async () => {
    if (isRecording) {
      const blob = await stopRecording();
      setStage("transcribing");
      runQuery(() =>
        voiceQuery(blob, {
          retrieval_mode: retrievalMode,
          enable_reranker: enableReranker,
        })
      );
    } else {
      await startRecording();
    }
  }, [isRecording, startRecording, stopRecording, retrievalMode, enableReranker, runQuery]);

  const isLoading = stage !== "idle" && stage !== "done";
  const currentStage = STAGES.find((s) => s.key === stage);

  return (
    <div
      style={{
        minHeight: "100vh",
        display: "flex",
        flexDirection: "column",
      }}
    >
      {/* ── Backend Status Banner ─────────────────────────────── */}
      {backendOnline === false && (
        <div
          style={{
            background: "linear-gradient(90deg, hsl(38,90%,18%), hsl(38,85%,14%))",
            borderBottom: "1px solid hsl(38,80%,35%)",
            padding: "0.55rem 1.5rem",
            display: "flex",
            alignItems: "center",
            gap: "0.6rem",
            fontSize: "0.82rem",
            color: "hsl(38,90%,72%)",
          }}
        >
          <span style={{ fontSize: "1rem" }}>⚠️</span>
          <strong>Demo Mode</strong> — Backend offline. Voice & text queries return mock responses.
          Set <code style={{ background: "rgba(255,255,255,0.1)", padding: "0 4px", borderRadius: 4 }}>VITE_API_URL</code> on Vercel once your backend is live.
        </div>
      )}
      {backendOnline === true && (
        <div
          style={{
            background: "linear-gradient(90deg, hsl(142,60%,14%), hsl(142,55%,11%))",
            borderBottom: "1px solid hsl(142,60%,28%)",
            padding: "0.55rem 1.5rem",
            display: "flex",
            alignItems: "center",
            gap: "0.6rem",
            fontSize: "0.82rem",
            color: "hsl(142,70%,62%)",
          }}
        >
          <span style={{ fontSize: "1rem" }}>🟢</span>
          Backend connected — live queries active.
        </div>
      )}

      {/* ── Header ───────────────────────────────────────────── */}
      <header
        style={{
          borderBottom: "1px solid var(--border-subtle)",
          padding: "1rem 1.5rem",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          background: "var(--bg-glass)",
          backdropFilter: "blur(20px)",
          position: "sticky",
          top: 0,
          zIndex: 100,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "0.75rem" }}>
          <div
            style={{
              width: 36,
              height: 36,
              borderRadius: "10px",
              background: "var(--gradient-brand)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              fontSize: "1.2rem",
              boxShadow: "var(--shadow-glow)",
            }}
          >
            🎙️
          </div>
          <div>
            <div
              style={{
                fontWeight: 700,
                fontSize: "1.1rem",
                letterSpacing: "-0.02em",
              }}
              className="gradient-text"
            >
              VaaniRAG
            </div>
            <div style={{ fontSize: "0.7rem", color: "var(--text-muted)", marginTop: "-2px" }}>
              Speak. Retrieve. Verify. Answer.
            </div>
          </div>
        </div>

        {/* Tab navigation */}
        <div className="tab-list">
          <button
            id="tab-query"
            className={`tab-btn ${activeTab === "query" ? "tab-btn-active" : ""}`}
            onClick={() => setActiveTab("query")}
          >
            Query
          </button>
          <button
            id="tab-analytics"
            className={`tab-btn ${activeTab === "analytics" ? "tab-btn-active" : ""}`}
            onClick={() => setActiveTab("analytics")}
          >
            Analytics
          </button>
        </div>
      </header>

      {/* ── Main Content ─────────────────────────────────────── */}
      <main style={{ flex: 1, padding: "2rem 1.5rem" }}>
        <div className="container">
          {activeTab === "analytics" ? (
            <>
              <h2 style={{ marginBottom: "1.5rem" }}>
                <span className="gradient-text">Live Analytics</span>
              </h2>
              <AnalyticsDashboard />
            </>
          ) : (
            <>
              {/* ── Hero Section ─────────────────────────────── */}
              {!result && !isLoading && (
                <div
                  style={{
                    textAlign: "center",
                    marginBottom: "2.5rem",
                    paddingTop: "1rem",
                  }}
                  className="animate-fade-in"
                >
                  <h1 style={{ marginBottom: "0.75rem" }}>
                    <span className="gradient-text">Voice-Enabled</span>
                    <br />
                    Multilingual RAG
                  </h1>
                  <p style={{ maxWidth: 480, margin: "0 auto", fontSize: "1rem" }}>
                    Ask questions by voice or text. Get answers grounded in your
                    knowledge base with full source citations.
                  </p>
                </div>
              )}

              {/* ── Input Card ───────────────────────────────── */}
              <div className="card" style={{ marginBottom: "1.5rem" }}>
                {/* Mic area */}
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: "1.5rem",
                    marginBottom: "1.5rem",
                  }}
                >
                  <button
                    id="btn-mic"
                    className={`mic-btn ${isRecording ? "mic-btn-recording" : "mic-btn-idle"}`}
                    onClick={handleMic}
                    disabled={isLoading}
                    aria-label={isRecording ? "Stop recording" : "Start recording"}
                  >
                    {isRecording ? "⬛" : "🎤"}
                  </button>

                  <div style={{ flex: 1 }}>
                    {isRecording ? (
                      <div>
                        <div
                          style={{
                            color: "hsl(356, 90%, 72%)",
                            fontWeight: 600,
                            marginBottom: "0.5rem",
                            fontSize: "0.95rem",
                          }}
                        >
                          Recording… click ⬛ to stop
                        </div>
                        {/* Audio level visualizer */}
                        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                          <div className="wave-container">
                            {[...Array(7)].map((_, i) => (
                              <div key={i} className="wave-bar" />
                            ))}
                          </div>
                          <div
                            style={{
                              height: "6px",
                              flex: 1,
                              background: "var(--border-subtle)",
                              borderRadius: "3px",
                              overflow: "hidden",
                            }}
                          >
                            <div
                              style={{
                                height: "100%",
                                width: `${audioLevel * 100}%`,
                                background: "hsl(356, 90%, 60%)",
                                borderRadius: "3px",
                                transition: "width 0.1s",
                              }}
                            />
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div>
                        <div
                          style={{
                            fontWeight: 500,
                            marginBottom: "0.25rem",
                            color: "var(--text-secondary)",
                          }}
                        >
                          Click the mic to speak, or type below
                        </div>
                        <div style={{ fontSize: "0.8rem", color: "var(--text-muted)" }}>
                          Supports English, Hindi, and other Indic languages
                        </div>
                      </div>
                    )}
                  </div>
                </div>

                {/* Text input */}
                <div className="input-wrap">
                  <span style={{ fontSize: "1rem", flexShrink: 0 }}>💬</span>
                  <input
                    id="input-text-query"
                    className="text-input"
                    value={textInput}
                    onChange={(e) => setTextInput(e.target.value)}
                    onKeyDown={(e) => e.key === "Enter" && !isLoading && handleTextSubmit()}
                    placeholder="Or type your question here…"
                    disabled={isLoading || isRecording}
                  />
                  <button
                    id="btn-submit"
                    className="btn btn-primary"
                    onClick={handleTextSubmit}
                    disabled={isLoading || !textInput.trim()}
                    style={{ flexShrink: 0 }}
                  >
                    {isLoading ? <span className="spinner" /> : "Search"}
                  </button>
                </div>

                {/* Config toggle */}
                <div style={{ marginTop: "1rem" }}>
                  <button
                    className="btn btn-secondary"
                    style={{ fontSize: "0.8rem", padding: "0.4rem 1rem" }}
                    onClick={() => setShowConfig((v) => !v)}
                  >
                    ⚙ {showConfig ? "Hide" : "Show"} options
                  </button>

                  {showConfig && (
                    <div
                      className="animate-slide-in"
                      style={{
                        display: "flex",
                        gap: "1rem",
                        flexWrap: "wrap",
                        marginTop: "0.75rem",
                        padding: "1rem",
                        background: "var(--bg-card)",
                        borderRadius: "var(--radius-md)",
                        border: "1px solid var(--border-subtle)",
                      }}
                    >
                      <label style={{ display: "flex", flexDirection: "column", gap: "0.25rem" }}>
                        <span style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                          Retrieval mode
                        </span>
                        <select
                          id="select-retrieval-mode"
                          value={retrievalMode}
                          onChange={(e) => setRetrievalMode(e.target.value as RetrievalMode)}
                          style={{
                            background: "var(--bg-surface)",
                            color: "var(--text-primary)",
                            border: "1px solid var(--border-subtle)",
                            borderRadius: "var(--radius-sm)",
                            padding: "0.35rem 0.6rem",
                            fontFamily: "var(--font-sans)",
                            fontSize: "0.85rem",
                          }}
                        >
                          <option value="dense">Dense only</option>
                          <option value="sparse">Sparse (BM25)</option>
                          <option value="hybrid">Hybrid (RRF)</option>
                        </select>
                      </label>

                      <label
                        style={{
                          display: "flex",
                          alignItems: "center",
                          gap: "0.5rem",
                          cursor: "pointer",
                        }}
                      >
                        <input
                          id="checkbox-reranker"
                          type="checkbox"
                          checked={enableReranker}
                          onChange={(e) => setEnableReranker(e.target.checked)}
                          style={{ accentColor: "var(--accent-primary)" }}
                        />
                        <span style={{ fontSize: "0.85rem", color: "var(--text-secondary)" }}>
                          Enable reranker
                        </span>
                      </label>
                    </div>
                  )}
                </div>
              </div>

              {/* ── Loading State ─────────────────────────────── */}
              {isLoading && (
                <div className="card animate-slide-in" style={{ marginBottom: "1.5rem" }}>
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: "1rem",
                      marginBottom: "1rem",
                    }}
                  >
                    <div className="loading-dots">
                      <div className="loading-dot" />
                      <div className="loading-dot" />
                      <div className="loading-dot" />
                    </div>
                    <span style={{ color: "var(--text-secondary)", fontWeight: 500 }}>
                      {currentStage?.label || "Processing…"}
                    </span>
                  </div>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: "0.5rem" }}>
                    {STAGES.map((s) => (
                      <div
                        key={s.key}
                        className={`pipeline-stage ${s.key === stage ? "pipeline-stage-active" : ""
                          }`}
                      >
                        {s.key === stage && (
                          <span
                            style={{
                              width: 8,
                              height: 8,
                              borderRadius: "50%",
                              background: "var(--accent-primary)",
                              display: "inline-block",
                              animation: "pulse-record 1s infinite",
                            }}
                          />
                        )}
                        {s.label.replace("…", "")}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* ── Error ─────────────────────────────────────── */}
              {(error || recError) && (
                <div className="error-alert animate-slide-in" style={{ marginBottom: "1.5rem" }}>
                  ⚠ {error || recError}
                </div>
              )}

              {/* ── Result ───────────────────────────────────── */}
              {result && (
                <div className="animate-slide-in">
                  {/* Transcript badge */}
                  {result.transcript && (
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: "0.5rem",
                        marginBottom: "1rem",
                        padding: "0.6rem 1rem",
                        background: "var(--bg-card)",
                        borderRadius: "var(--radius-full)",
                        border: "1px solid var(--border-subtle)",
                        fontSize: "0.9rem",
                      }}
                    >
                      <span style={{ color: "var(--text-muted)" }}>🎙</span>
                      <span style={{ color: "var(--text-secondary)" }}>Transcript:</span>
                      <span style={{ color: "var(--text-primary)", fontStyle: "italic" }}>
                        "{result.transcript}"
                      </span>
                    </div>
                  )}

                  {/* Answer card */}
                  <div className="card" style={{ marginBottom: "1rem" }}>
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: "0.75rem",
                        marginBottom: "1rem",
                      }}
                    >
                      <h2 style={{ fontSize: "1rem", fontWeight: 600 }}>Answer</h2>
                      {result.grounded ? (
                        <span className="badge badge-success">✓ Grounded</span>
                      ) : (
                        <span className="badge badge-warning">⚠ Abstained</span>
                      )}
                      {result.confidence > 0 && (
                        <span
                          className="badge badge-info"
                          style={{ marginLeft: "auto" }}
                        >
                          confidence: {(result.confidence * 100).toFixed(0)}%
                        </span>
                      )}
                    </div>

                    <div
                      className={`answer-box ${result.grounded ? "answer-box-grounded" : "answer-box-abstained"
                        }`}
                    >
                      <p className="answer-text">{result.answer}</p>
                    </div>
                  </div>

                  {/* Sources */}
                  {result.sources.length > 0 && (
                    <div className="card" style={{ marginBottom: "1rem" }}>
                      <SourcesPanel sources={result.sources} />
                    </div>
                  )}

                  {/* Latency */}
                  <div className="card">
                    <LatencyPanel latency={result.latency} />
                  </div>

                  {/* New query button */}
                  <div style={{ textAlign: "center", marginTop: "1.5rem" }}>
                    <button
                      id="btn-new-query"
                      className="btn btn-secondary"
                      onClick={() => {
                        setResult(null);
                        setStage("idle");
                        setError(null);
                        setTextInput("");
                      }}
                    >
                      ← Ask another question
                    </button>
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </main>

      {/* ── Footer ───────────────────────────────────────────── */}
      <footer
        style={{
          borderTop: "1px solid var(--border-subtle)",
          padding: "1rem 1.5rem",
          textAlign: "center",
          color: "var(--text-muted)",
          fontSize: "0.78rem",
        }}
      >
        VaaniRAG — Voice-Enabled Multilingual RAG ·{" "}
        <a
          href="/docs"
          target="_blank"
          rel="noreferrer"
          style={{ color: "var(--accent-primary)", textDecoration: "none" }}
        >
          API Docs
        </a>{" "}
        ·{" "}
        <span>
          Dataset: <code className="mono">ai4bharat/MSMARCO-XI</code>
        </span>
      </footer>
    </div>
  );
}
