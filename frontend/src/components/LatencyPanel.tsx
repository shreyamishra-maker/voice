// Latency visualization component
import type { LatencyBreakdown } from "../types";

interface Props {
  latency: LatencyBreakdown;
}

const STAGE_CONFIG: { key: keyof LatencyBreakdown; label: string; color: string }[] = [
  { key: "stt_ms", label: "STT", color: "hsl(196, 100%, 50%)" },
  { key: "embedding_ms", label: "Embed", color: "hsl(258, 90%, 66%)" },
  { key: "retrieval_ms", label: "Retrieval", color: "hsl(280, 80%, 60%)" },
  { key: "reranking_ms", label: "Rerank", color: "hsl(38, 98%, 58%)" },
  { key: "generation_ms", label: "Generate", color: "hsl(152, 78%, 50%)" },
];

export function LatencyPanel({ latency }: Props) {
  const total = latency.total_ms || 1;

  const stages = STAGE_CONFIG.filter(
    (s) => latency[s.key] !== undefined && latency[s.key] !== null
  );

  return (
    <div>
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          marginBottom: "0.75rem",
        }}
      >
        <h3 style={{ fontSize: "0.85rem", color: "var(--text-muted)", fontWeight: 500 }}>
          ⚡ Pipeline Latency
        </h3>
        <span
          style={{
            fontFamily: "var(--font-mono)",
            fontSize: "1.1rem",
            fontWeight: 700,
            color: "var(--accent-primary)",
          }}
        >
          {total.toFixed(0)}ms total
        </span>
      </div>

      {/* Stacked bar */}
      <div
        style={{
          height: "8px",
          borderRadius: "4px",
          overflow: "hidden",
          display: "flex",
          background: "var(--bg-card)",
          marginBottom: "0.75rem",
        }}
      >
        {stages.map((s) => {
          const val = (latency[s.key] as number) || 0;
          return (
            <div
              key={s.key}
              data-tooltip={`${s.label}: ${val.toFixed(0)}ms`}
              style={{
                width: `${(val / total) * 100}%`,
                background: s.color,
                transition: "width 0.6s cubic-bezier(0.4,0,0.2,1)",
              }}
            />
          );
        })}
      </div>

      {/* Individual stage cards */}
      <div className="latency-grid">
        {stages.map((s) => {
          const val = (latency[s.key] as number) || 0;
          const pct = total > 0 ? (val / total) * 100 : 0;
          return (
            <div key={s.key} className="latency-item">
              <div
                className="latency-value"
                style={{ color: s.color }}
              >
                {val.toFixed(0)}ms
              </div>
              <div className="latency-label">{s.label}</div>
              <div className="latency-bar-wrap">
                <div
                  className="latency-bar-fill"
                  style={{ width: `${pct}%`, background: s.color }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
