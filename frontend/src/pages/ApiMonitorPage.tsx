import { useEffect, useState } from "react";
import { fetchApiUsage, toggleOfflineMode } from "../api";

export function ApiMonitorPage() {
  const [data, setData] = useState<Awaited<ReturnType<typeof fetchApiUsage>> | null>(null);
  const [loading, setLoading] = useState(false);
  const [adminToken, setAdminToken] = useState("");
  const [error, setError] = useState("");

  async function load() {
    setData(await fetchApiUsage());
  }

  useEffect(() => {
    void load();
  }, []);

  async function flipOffline(nextVal: boolean) {
    setLoading(true);
    setError("");
    try {
      await toggleOfflineMode(nextVal, adminToken);
      await load();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }

  const nvidiaStats = data?.usage.by_provider["nvidia_nemotron"];
  const geminiStats = data?.usage.by_provider["gemini_vision"];

  return (
    <div>
      <div className="page-header">
        <div>
          <h2>Cloud API Monitor &amp; Offline Switch</h2>
          <p>
            Track free-tier rate limits, response cache hits, failures, and force full offline mode.
          </p>
        </div>
        <div className="row-flex">
          <input
            type="password"
            value={adminToken}
            onChange={(event) => setAdminToken(event.target.value)}
            placeholder="Admin token"
            aria-label="Admin token for offline mode changes"
          />
          <button
            className={`btn ${data?.offline_mode ? "btn-danger" : "btn-primary"}`}
            disabled={loading || !data || !adminToken}
            onClick={() => void flipOffline(!data?.offline_mode)}
          >
            {data?.offline_mode ? "Offline Mode: ON (Click to Allow Cloud)" : "Offline Mode: OFF (Switch to Offline)"}
          </button>
        </div>
      </div>

      {error ? <div className="alert alert-error">{error}</div> : null}

      <div className="grid-3" style={{ marginBottom: 18 }}>
        <div className="card">
          <h3>Google Gemini Vision</h3>
          <div className="muted">
            Key configured: <strong>{data?.providers?.gemini?.api_key_configured ? "Yes" : "No"}</strong>
          </div>
          <div className="muted">
            Model: <strong>{String(data?.providers?.gemini?.configured_model ?? "-")}</strong>
          </div>
          <div className="muted" style={{ marginTop: 8 }}>
            Today: {geminiStats?.today_calls ?? 0} / {data?.limits?.gemini?.max_rpd ?? 0} RPD |{" "}
            {geminiStats?.minute_calls ?? 0} / {data?.limits?.gemini?.max_rpm ?? 0} RPM
          </div>
          <div className="muted">
            Cache hits: {geminiStats?.cache_hits ?? 0} | Failures: {geminiStats?.failures ?? 0}
          </div>
        </div>

        <div className="card">
          <h3>NVIDIA Nemotron 3.5 Parse</h3>
          <div className="muted">
            Key configured: <strong>{data?.providers?.nvidia?.api_key_configured ? "Yes" : "No"}</strong>
          </div>
          <div className="muted">
            Model: <strong>{String(data?.providers?.nvidia?.model_id ?? "-")}</strong>
          </div>
          <div className="muted" style={{ marginTop: 8 }}>
            Today: {nvidiaStats?.today_calls ?? 0} / {data?.limits?.nvidia?.max_rpd ?? 0} RPD |{" "}
            {nvidiaStats?.minute_calls ?? 0} / {data?.limits?.nvidia?.max_rpm ?? 0} RPM
          </div>
          <div className="muted">
            Cache hits: {nvidiaStats?.cache_hits ?? 0} | Failures: {nvidiaStats?.failures ?? 0}
          </div>
        </div>

        <div className="card">
          <h3>Response Deduplication Cache</h3>
          <div className="stat-value">{data?.usage.cached_entries ?? 0}</div>
          <div className="muted" style={{ marginTop: 6 }}>
            SHA-256 cached cloud OCR entries preventing duplicate API quota expenditure.
          </div>
        </div>
      </div>
    </div>
  );
}
