import { useEffect, useState } from "react";
import { activateModel, fetchModels } from "../api";
import type { ModelVersion } from "../types";

export function ModelsPage() {
  const [models, setModels] = useState<ModelVersion[]>([]);
  const [activePath, setActivePath] = useState("");
  const [adminToken, setAdminToken] = useState("");
  const [msg, setMsg] = useState<string | null>(null);

  async function load() {
    const res = await fetchModels();
    setModels(res.models);
    setActivePath(res.active_orus_weights);
  }

  useEffect(() => {
    void load();
  }, []);

  async function handleActivate(id: string) {
    setMsg(null);
    try {
      await activateModel(id, adminToken);
      setMsg("Model version activated.");
      await load();
    } catch (e) {
      setMsg(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <h2>Model Management &amp; Rollback</h2>
          <p>
            Inspect installed engines, validation/test metrics, and switch or roll back active
            checkpoints.
          </p>
        </div>
        <span className="badge badge-neutral">Active Weights: {activePath}</span>
      </div>

      <div className="card" style={{ marginBottom: 18 }}>
        <div className="row-flex">
          <input
            type="password"
            className="input"
            style={{ maxWidth: 320 }}
            placeholder="Admin Token (required to switch/rollback)"
            value={adminToken}
            onChange={(e) => setAdminToken(e.target.value)}
          />
          {msg && <span className="badge badge-neutral">{msg}</span>}
        </div>
      </div>

      <div className="card">
        <table className="table">
          <thead>
            <tr>
              <th>Engine</th>
              <th>Version</th>
              <th>Status</th>
              <th>Val CER</th>
              <th>Test CER</th>
              <th>Path / Notes</th>
              <th>Action</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.id}>
                <td><strong>{m.engine}</strong></td>
                <td>
                  {m.version}{" "}
                  {m.is_active && <span className="badge badge-ok">Active</span>}
                </td>
                <td>{m.status}</td>
                <td>{m.cer_val !== null ? m.cer_val.toFixed(4) : "—"}</td>
                <td>{m.cer_test !== null ? m.cer_test.toFixed(4) : "—"}</td>
                <td className="muted">
                  <div>{m.path}</div>
                  <div>{m.notes}</div>
                </td>
                <td>
                  {!m.is_active && m.engine === "orus" && (
                    <button className="btn" onClick={() => void handleActivate(m.id)}>
                      Activate / Rollback
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
