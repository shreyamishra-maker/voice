// Analytics dashboard component
import { useEffect, useState } from "react";
import { getAnalytics } from "../services/api";
import type { AnalyticsData } from "../types";

export function AnalyticsDashboard() {
  const [data, setData] = useState<AnalyticsData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const load = async () => {
      try {
        setData(await getAnalytics());
      } catch (e) {
        setError(e instanceof Error ? e.message : "Failed to load analytics");
      } finally {
        setLoading(false);
      }
    };
    load();
    const interval = setInterval(load, 10000);
    return () => clearInterval(interval);
  }, []);

  if (loading)
    return (
      <div style={{ textAlign: "center", padding: "2rem", color: "var(--text-muted)" }}>
        <div className="spinner" style={{ margin: "0 auto" }} />
      </div>
    );

  if (error)
    return (
      <div className="error-alert" style={{ margin: "1rem 0" }}>
        ⚠ {error}
      </div>
    );

  if (!data) return null;

  const { summary, latency_ms, avg_latency_ms, stage_avg_ms } = data;
  const successRate =
    summary.total_requests > 0
      ? ((summary.successful / summary.total_requests) * 100).toFixed(1)
      : "—";

  const StatCard = ({
    label,
    value,
    sub,
    color,
  }: {
    label: string;
    value: string | number;
    sub?: string;
    color?: string;
  }) => (
    <div className="card card-sm" style={{ textAlign: "center" }}>
      <div
        style={{
          fontSize: "1.8rem",
          fontWeight: 700,
          fontFamily: "var(--font-mono)",
          color: color || "var(--accent-primary)",
          lineHeight: 1.2,
        }}
      >
        {value}
      </div>
      <div
        style={{ fontSize: "0.75rem", color: "var(--text-muted)", marginTop: "0.25rem" }}
      >
        {label}
      </div>
      {sub && (
        <div style={{ fontSize: "0.7rem", color: "var(--text-muted)", marginTop: "0.1rem" }}>
          {sub}
        </div>
      )}
    </div>
  );

  return (
    <div className="animate-slide-in">
      {/* Summary stats */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(120px, 1fr))",
          gap: "0.75rem",
          marginBottom: "1.5rem",
        }}
      >
        <StatCard label="Total Requests" value={summary.total_requests} />
        <StatCard
          label="Success Rate"
          value={`${successRate}%`}
          color="hsl(152, 78%, 55%)"
        />
        <StatCard
          label="Abstained"
          value={summary.abstained}
          color="hsl(38, 98%, 65%)"
        />
        <StatCard
          label="Blocked"
          value={summary.guardrail_blocked}
          color="hsl(356, 90%, 65%)"
        />
      </div>

      {/* Percentile table */}
      {latency_ms.p50 > 0 && (
        <div className="card card-sm" style={{ marginBottom: "1rem" }}>
          <h3
            style={{ fontSize: "0.85rem", color: "var(--text-muted)", marginBottom: "0.75rem" }}
          >
            📊 Latency Percentiles (all requests)
          </h3>
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(5, 1fr)",
              gap: "0.5rem",
              textAlign: "center",
            }}
          >
            {(
              [
                ["P50", latency_ms.p50],
                ["P70", latency_ms.p70],
                ["P95", latency_ms.p95],
                ["P99", latency_ms.p99],
                ["P100", latency_ms.p100],
              ] as [string, number][]
            ).map(([label, val]) => (
              <div key={label}>
                <div
                  style={{
                    fontFamily: "var(--font-mono)",
                    fontSize: "1rem",
                    fontWeight: 600,
                    color:
                      val < 200
                        ? "hsl(152, 78%, 55%)"
                        : val < 500
                        ? "hsl(38, 98%, 65%)"
                        : "hsl(356, 90%, 65%)",
                  }}
                >
                  {val.toFixed(0)}ms
                </div>
                <div
                  style={{
                    fontSize: "0.7rem",
                    color: "var(--text-muted)",
                    marginTop: "0.1rem",
                  }}
                >
                  {label}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Stage averages */}
      {Object.keys(stage_avg_ms).length > 0 && (
        <div className="card card-sm">
          <h3
            style={{ fontSize: "0.85rem", color: "var(--text-muted)", marginBottom: "0.75rem" }}
          >
            🔬 Stage Averages
          </h3>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
            {Object.entries(stage_avg_ms).map(([stage, ms]) => (
              <div
                key={stage}
                style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}
              >
                <span style={{ fontSize: "0.85rem", color: "var(--text-secondary)" }}>
                  {stage.replace(/_ms$/, "").replace(/_/g, " ")}
                </span>
                <span
                  style={{
                    fontFamily: "var(--font-mono)",
                    fontSize: "0.85rem",
                    color: "var(--accent-primary)",
                  }}
                >
                  {ms.toFixed(0)}ms avg
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
