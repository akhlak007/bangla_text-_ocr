import { useEffect, useState } from "react";
import { fetchMetrics } from "../api";

export function EvaluationPage() {
  const [rows, setRows] = useState<Array<Record<string, string>>>([]);
  const [runtime, setRuntime] = useState<Record<string, Record<string, number | null>>>({});

  async function load() {
    const res = await fetchMetrics();
    setRows(res.baseline_benchmarks);
    setRuntime(res.runtime);
  }

  useEffect(() => {
    void load();
  }, []);

  return (
    <div>
      <div className="page-header">
        <div>
          <h2>Evaluation Dashboard</h2>
          <p>
            Real measured CER, WER, Grapheme Error Rate, conjunct errors, and inference latency
            from local benchmarks (no simulated results).
          </p>
        </div>
        <button className="btn" onClick={() => void load()}>Reload Benchmarks</button>
      </div>

      <div className="grid-4" style={{ marginBottom: 18 }}>
        <div className="card">
          <div className="stat-label">OCR Requests Logged</div>
          <div className="stat-value">{runtime.ocr?.total_requests ?? 0}</div>
        </div>
        <div className="card">
          <div className="stat-label">Mean Local Confidence</div>
          <div className="stat-value">
            {runtime.ocr?.avg_confidence !== null && runtime.ocr?.avg_confidence !== undefined
              ? Number(runtime.ocr.avg_confidence).toFixed(3)
              : "—"}
          </div>
        </div>
        <div className="card">
          <div className="stat-label">Mean Latency</div>
          <div className="stat-value">
            {runtime.ocr?.avg_latency_ms !== null && runtime.ocr?.avg_latency_ms !== undefined
              ? `${Math.round(Number(runtime.ocr.avg_latency_ms))} ms`
              : "—"}
          </div>
        </div>
        <div className="card">
          <div className="stat-label">Verified Feedback Rows</div>
          <div className="stat-value">{runtime.feedback?.verified_count ?? 0}</div>
        </div>
      </div>

      <div className="card">
        <h3>Benchmark Results (`reports/baseline_results.csv`)</h3>
        {rows.length === 0 ? (
          <div className="muted">
            No benchmark CSV found yet. Run <code>python scripts/run_benchmarks.py</code> to generate
            actual measurements.
          </div>
        ) : (
          <div style={{ overflowX: "auto" }}>
            <table className="table">
              <thead>
                <tr>
                  {Object.keys(rows[0]).map((col) => (
                    <th key={col}>{col}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((r, i) => (
                  <tr key={i}>
                    {Object.keys(rows[0]).map((col) => (
                      <td key={col}>{r[col]}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
