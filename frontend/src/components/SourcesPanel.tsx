// Source citations component
import { useState } from "react";
import type { Source } from "../types";

interface Props {
  sources: Source[];
}

export function SourcesPanel({ sources }: Props) {
  const [expanded, setExpanded] = useState<string | null>(null);

  if (!sources.length) return null;

  return (
    <div>
      <h3
        style={{
          fontSize: "0.85rem",
          color: "var(--text-muted)",
          fontWeight: 500,
          marginBottom: "0.75rem",
        }}
      >
        📄 Retrieved Sources ({sources.length})
      </h3>
      <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
        {sources.map((src) => {
          const isOpen = expanded === src.chunk_id;
          const displayScore = src.rerank_score ?? src.score;
          const scoreLabel = src.rerank_score !== undefined ? "rerank" : "score";
          return (
            <div
              key={src.chunk_id}
              className="source-item"
              style={{ flexDirection: "column" }}
              onClick={() => setExpanded(isOpen ? null : src.chunk_id)}
            >
              <div style={{ display: "flex", gap: "0.5rem", alignItems: "center" }}>
                <span className="source-id">{src.chunk_id}</span>
                <span
                  style={{
                    fontFamily: "var(--font-mono)",
                    fontSize: "0.72rem",
                    color:
                      displayScore > 0.7
                        ? "hsl(152, 78%, 55%)"
                        : displayScore > 0.4
                        ? "hsl(38, 98%, 65%)"
                        : "var(--text-muted)",
                    background:
                      displayScore > 0.7
                        ? "hsla(152, 78%, 50%, 0.1)"
                        : displayScore > 0.4
                        ? "hsla(38, 98%, 58%, 0.1)"
                        : "var(--bg-card)",
                    padding: "1px 7px",
                    borderRadius: "9999px",
                    border: "1px solid currentColor",
                    opacity: 0.8,
                  }}
                >
                  {scoreLabel}: {displayScore.toFixed(3)}
                </span>
                <span
                  style={{
                    marginLeft: "auto",
                    color: "var(--text-muted)",
                    fontSize: "0.75rem",
                    transition: "transform 0.2s",
                    transform: isOpen ? "rotate(180deg)" : "none",
                  }}
                >
                  ▾
                </span>
              </div>
              {!isOpen && (
                <p
                  style={{
                    fontSize: "0.8rem",
                    color: "var(--text-muted)",
                    lineHeight: 1.5,
                    margin: "0.25rem 0 0",
                    overflow: "hidden",
                    display: "-webkit-box",
                    WebkitLineClamp: 2,
                    WebkitBoxOrient: "vertical",
                  }}
                >
                  {src.text}
                </p>
              )}
              {isOpen && (
                <p
                  style={{
                    fontSize: "0.82rem",
                    color: "var(--text-secondary)",
                    lineHeight: 1.65,
                    margin: "0.25rem 0 0",
                    whiteSpace: "pre-wrap",
                  }}
                >
                  {src.text}
                </p>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
