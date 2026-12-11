import { useEffect, useState } from "react";
import { fetchDatasets, fetchFeedback, updateFeedback } from "../api";
import type { DatasetRecord, FeedbackItem } from "../types";

export function DatasetManagerPage() {
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [eligibleCount, setEligibleCount] = useState(0);
  const [filterMode, setFilterMode] = useState<"all" | "verified" | "eligible">("all");
  const [samples, setSamples] = useState<FeedbackItem[]>([]);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState("");
  const [adminToken, setAdminToken] = useState("");
  const [message, setMessage] = useState("");

  async function loadAll() {
    const dRes = await fetchDatasets();
    setDatasets(dRes.datasets);
    setEligibleCount(dRes.verified_feedback_count);
    if (adminToken) {
      const fRes = await fetchFeedback(
        adminToken,
        filterMode === "verified",
        filterMode === "eligible"
      );
      setSamples(fRes.items);
      setMessage("");
    } else {
      setSamples([]);
      setMessage("Enter the reviewer admin token to load retained correction samples.");
    }
  }

  useEffect(() => {
    void loadAll();
  }, [filterMode, adminToken]);

  async function saveLabel(id: string) {
    await updateFeedback(id, { corrected_text: editDraft }, adminToken);
    setEditingId(null);
    await loadAll();
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <h2>Dataset Manager</h2>
          <p>
            Track source datasets, license boundaries, benchmark isolation, and verified
            human-corrected training samples.
          </p>
        </div>
        <div className="row-flex">
          <input
            className="input"
            type="password"
            value={adminToken}
            onChange={(event) => setAdminToken(event.target.value)}
            placeholder="Reviewer admin token"
            aria-label="Reviewer admin token"
          />
          <span className="badge badge-ok">Verified Training-Eligible Samples: {eligibleCount}</span>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 18 }}>
        <h3>Registered Datasets &amp; Licenses</h3>
        {datasets.length === 0 ? (
          <div className="muted">
            No dataset inventory synced yet. Run <code>python scripts/acquire_datasets.py</code> to
            inspect and register licensed Bengali handwriting datasets.
          </div>
        ) : (
          <table className="table">
            <thead>
              <tr>
                <th>Dataset</th>
                <th>License</th>
                <th>Commercial</th>
                <th>Role</th>
                <th>Samples</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {datasets.map((d) => (
                <tr key={d.name}>
                  <td>
                    <strong>{d.name}</strong>
                    <div className="muted">{d.source_url}</div>
                  </td>
                  <td>{d.license}</td>
                  <td>
                    <span className={`badge ${d.commercial_allowed ? "badge-ok" : "badge-warn"}`}>
                      {d.commercial_allowed ? "Allowed" : "Non-Commercial / Restricted"}
                    </span>
                  </td>
                  <td>{d.benchmark_only ? "Benchmark Only (Isolated)" : "Training Eligible"}</td>
                  <td>{d.sample_count}</td>
                  <td><span className="badge badge-neutral">{d.status}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <div className="card">
        {message ? <div className="alert">{message}</div> : null}
        <div className="row-flex" style={{ justifyContent: "space-between", marginBottom: 12 }}>
          <h3 style={{ margin: 0 }}>Verified Samples &amp; Label Editor</h3>
          <div className="row-flex">
            <button className={`btn ${filterMode === "all" ? "btn-primary" : ""}`} onClick={() => setFilterMode("all")}>
              All ({samples.length})
            </button>
            <button className={`btn ${filterMode === "verified" ? "btn-primary" : ""}`} onClick={() => setFilterMode("verified")}>
              Verified Only
            </button>
            <button className={`btn ${filterMode === "eligible" ? "btn-primary" : ""}`} onClick={() => setFilterMode("eligible")}>
              Training Eligible
            </button>
          </div>
        </div>
        {samples.length === 0 ? (
          <div className="muted">No samples match the current filter.</div>
        ) : (
          <table className="table">
            <thead>
              <tr>
                <th>Sample</th>
                <th>Label</th>
                <th>Status</th>
                <th>License</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {samples.map((s) => (
                <tr key={s.id}>
                  <td className="muted">{s.image_sha256.slice(0, 12)} (line {s.line_index + 1})</td>
                  <td>
                    {editingId === s.id ? (
                      <input className="input" value={editDraft} onChange={(e) => setEditDraft(e.target.value)} />
                    ) : (
                      s.corrected_text
                    )}
                  </td>
                  <td>{s.verification_status}</td>
                  <td>{s.dataset_license}</td>
                  <td>
                    {editingId === s.id ? (
                      <button className="btn btn-primary" onClick={() => void saveLabel(s.id)}>Save</button>
                    ) : (
                      <button
                        className="btn"
                        onClick={() => {
                          setEditingId(s.id);
                          setEditDraft(s.corrected_text);
                        }}
                      >
                        Edit Label
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
