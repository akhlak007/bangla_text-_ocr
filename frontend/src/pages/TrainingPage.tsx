import { useEffect, useState } from "react";
import { cancelTraining, fetchTrainingStatus, startTraining } from "../api";
import type { TrainingJob } from "../types";

export function TrainingPage() {
  const [engine, setEngine] = useState<"orus" | "gradet">("orus");
  const [steps, setSteps] = useState(6);
  const [lr, setLr] = useState(0.00002);
  const [batchSize, setBatchSize] = useState(4);
  const [dryRun, setDryRun] = useState(false);
  const [adminToken, setAdminToken] = useState("");
  const [jobs, setJobs] = useState<TrainingJob[]>([]);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  async function loadJobs() {
    const res = await fetchTrainingStatus();
    setJobs(res.jobs);
  }

  useEffect(() => {
    void loadJobs();
  }, []);

  async function handleStart() {
    setErr(null);
    setMsg(null);
    try {
      const res = await startTraining({ engine, steps, lr, batch_size: batchSize, dry_run: dryRun }, adminToken);
      setMsg(`Started training job ${res.job.id} (${res.job.status})`);
      await loadJobs();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }

  async function handleCancel(jobId: string) {
    setErr(null);
    try {
      await cancelTraining(jobId, adminToken);
      await loadJobs();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <h2>Model Training &amp; Smoke Runs</h2>
          <p>
            Configure and trigger authenticated fine-tuning runs. Full multi-hour runs should use
            the Colab/Kaggle notebooks when running on CPU-only hardware.
          </p>
        </div>
        <button className="btn" onClick={() => void loadJobs()}>Refresh Status</button>
      </div>

      <div className="card" style={{ marginBottom: 18 }}>
        <h3>Launch Configuration</h3>
        <div className="grid-4">
          <div>
            <label className="muted">Engine</label>
            <select value={engine} onChange={(e) => setEngine(e.target.value as "orus" | "gradet")}>
              <option value="orus">Orus-OCR (RecNet BiLSTM+CTC)</option>
              <option value="gradet">GraDeT-HTR (Smoke Architecture)</option>
            </select>
          </div>
          <div>
            <label className="muted">Steps</label>
            <input type="number" className="input" value={steps} onChange={(e) => setSteps(Number(e.target.value))} />
          </div>
          <div>
            <label className="muted">Learning Rate</label>
            <input type="number" step="0.00001" className="input" value={lr} onChange={(e) => setLr(Number(e.target.value))} />
          </div>
          <div>
            <label className="muted">Batch Size</label>
            <input type="number" className="input" value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))} />
          </div>
        </div>
        <div className="grid-2" style={{ marginTop: 12 }}>
          <div>
            <label className="muted">Admin Token (OCR_ADMIN_TOKEN)</label>
            <input
              type="password"
              className="input"
              value={adminToken}
              onChange={(e) => setAdminToken(e.target.value)}
              placeholder="Required to authorize training start/cancel"
            />
          </div>
          <div style={{ display: "flex", alignItems: "flex-end", gap: 12 }}>
            <label style={{ fontSize: 13 }}>
              <input type="checkbox" checked={dryRun} onChange={(e) => setDryRun(e.target.checked)} /> Dry-run config check only
            </label>
            <button className="btn btn-primary" onClick={() => void handleStart()}>
              Start Training
            </button>
          </div>
        </div>
        {msg && <div className="badge badge-ok" style={{ marginTop: 10 }}>{msg}</div>}
        {err && <div className="badge badge-danger" style={{ marginTop: 10 }}>{err}</div>}
      </div>

      <div className="card">
        <h3>Training Jobs &amp; Checkpoints ({jobs.length})</h3>
        {jobs.length === 0 ? (
          <div className="muted">No training jobs recorded yet.</div>
        ) : (
          <table className="table">
            <thead>
              <tr>
                <th>Job ID</th>
                <th>Engine</th>
                <th>Status</th>
                <th>Metrics / Loss</th>
                <th>Checkpoint</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {jobs.map((j) => (
                <tr key={j.id}>
                  <td className="muted">{j.id.slice(0, 8)}</td>
                  <td>{j.engine}</td>
                  <td>
                    <span className={`badge ${j.status === "completed" ? "badge-ok" : j.status === "failed" ? "badge-danger" : "badge-warn"}`}>
                      {j.status}
                    </span>
                  </td>
                  <td className="muted">
                    {j.metrics?.latest
                      ? `step=${j.metrics.latest.step ?? "-"}, loss=${j.metrics.latest.train_loss ?? "-"}, val_cer=${j.metrics.latest.val_cer ?? "-"}`
                      : j.metrics?.losses
                      ? `losses=${j.metrics.losses.join(", ")}`
                      : j.error_message || "pending"}
                  </td>
                  <td className="muted">{j.checkpoint_path || "-"}</td>
                  <td>
                    {j.status === "running" && (
                      <button className="btn btn-danger" onClick={() => void handleCancel(j.id)}>
                        Cancel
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
