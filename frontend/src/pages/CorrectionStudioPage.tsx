import { useEffect, useState } from "react";
import { fetchFeedback, fetchProtectedImageUrl, updateFeedback } from "../api";
import type { FeedbackItem } from "../types";

export function CorrectionStudioPage() {
  const [items, setItems] = useState<FeedbackItem[]>([]);
  const [selected, setSelected] = useState<FeedbackItem | null>(null);
  const [correctedText, setCorrectedText] = useState("");
  const [status, setStatus] = useState<"pending" | "verified" | "rejected">("verified");
  const [consent, setConsent] = useState(false);
  const [eligible, setEligible] = useState(false);
  const [license, setLicense] = useState("user-contributed");
  const [saving, setSaving] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [adminToken, setAdminToken] = useState("");
  const [imageUrl, setImageUrl] = useState<string | null>(null);

  async function load() {
    if (!adminToken) {
      setMsg("Enter the reviewer admin token to load retained documents.");
      return;
    }
    const res = await fetchFeedback(adminToken, false, false);
    setItems(res.items);
    if (res.items.length > 0 && !selected) {
      selectItem(res.items[0]);
    }
  }

  useEffect(() => {
    if (!selected || !adminToken) {
      setImageUrl(null);
      return;
    }
    let active = true;
    let objectUrl: string | null = null;
    void fetchProtectedImageUrl(selected.image_sha256, adminToken)
      .then((url) => {
        objectUrl = url;
        if (active) setImageUrl(url);
      })
      .catch((error) => {
        if (active) setMsg(error instanceof Error ? error.message : String(error));
      });
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [selected?.id, selected?.image_sha256, adminToken]);

  function selectItem(it: FeedbackItem) {
    setSelected(it);
    setCorrectedText(it.corrected_text);
    setStatus(it.verification_status);
    setConsent(it.consent_given);
    setEligible(it.training_eligible);
    setLicense(it.dataset_license);
    setMsg(null);
  }

  async function handleSave() {
    if (!selected) return;
    setSaving(true);
    setMsg(null);
    try {
      const res = await updateFeedback(selected.id, {
        corrected_text: correctedText,
        verification_status: status,
        consent_given: consent,
        training_eligible: eligible,
        dataset_license: license,
      }, adminToken);
      setMsg("Saved verified correction.");
      setSelected(res.item);
      await load();
    } catch (e) {
      setMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <h2>Human Correction Studio</h2>
          <p>
            Inspect side-by-side image crops, local vs cloud predictions, and approve verified
            ground truth for periodic fine-tuning.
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
          <button className="btn" disabled={!adminToken} onClick={() => void load()}>Refresh Queue</button>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3>Review Queue ({items.length})</h3>
          {items.length === 0 ? (
            <div className="muted">
              No correction items queued yet. Run OCR in the Playground and click &quot;Review Line&quot;
              on any line to queue it here.
            </div>
          ) : (
            <div style={{ maxHeight: 480, overflowY: "auto" }}>
              {items.map((it) => (
                <div
                  key={it.id}
                  onClick={() => selectItem(it)}
                  className={`line-row ${it.verification_status === "pending" ? "uncertain" : ""}`}
                  style={{
                    cursor: "pointer",
                    borderWidth: selected?.id === it.id ? 2 : 1,
                    borderColor: selected?.id === it.id ? "var(--accent)" : undefined,
                  }}
                >
                  <div className="row-flex" style={{ justifyContent: "space-between" }}>
                    <strong>{it.local_prediction || "(empty)"}</strong>
                    <span
                      className={`badge ${
                        it.verification_status === "verified"
                          ? "badge-ok"
                          : it.verification_status === "rejected"
                          ? "badge-danger"
                          : "badge-warn"
                      }`}
                    >
                      {it.verification_status}
                    </span>
                  </div>
                  <div className="muted" style={{ marginTop: 4 }}>
                    Model: {it.source_model} | Training eligible: {it.training_eligible ? "Yes" : "No"}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="card">
          <h3>Side-by-Side Verification</h3>
          {!selected ? (
            <div className="muted">Select an item from the queue to verify.</div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div className="preview-stage">
                {imageUrl ? <img src={imageUrl} alt="Source document" /> : <div className="muted">Loading protected image…</div>}
              </div>
              <div>
                <div className="muted">Local OCR Prediction ({selected.source_model})</div>
                <div className="line-row">{selected.local_prediction}</div>
              </div>
              {selected.cloud_prediction && (
                <div>
                  <div className="muted">Cloud Suggestion ({selected.cloud_provider}) — not ground truth</div>
                  <div className="line-row">{selected.cloud_prediction}</div>
                </div>
              )}
              <div>
                <label className="muted">Verified Transcription</label>
                <textarea
                  className="bengali-textarea"
                  style={{ minHeight: 110 }}
                  value={correctedText}
                  onChange={(e) => setCorrectedText(e.target.value)}
                />
              </div>
              <div className="grid-2">
                <div>
                  <label className="muted">Verification Status</label>
                  <select value={status} onChange={(e) => setStatus(e.target.value as typeof status)}>
                    <option value="pending">Pending Review</option>
                    <option value="verified">Verified Ground Truth</option>
                    <option value="rejected">Rejected / Unusable</option>
                  </select>
                </div>
                <div>
                  <label className="muted">License Tag</label>
                  <input className="input" value={license} onChange={(e) => setLicense(e.target.value)} />
                </div>
              </div>
              <label style={{ fontSize: 13 }}>
                <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} /> User consent obtained for dataset retention
              </label>
              <label style={{ fontSize: 13 }}>
                <input
                  type="checkbox"
                  checked={eligible}
                  disabled={!consent || status !== "verified"}
                  onChange={(e) => setEligible(e.target.checked)}
                /> Eligible for fine-tuning (requires Verified + Consent)
              </label>
              <div className="row-flex">
                <button className="btn btn-primary" disabled={saving} onClick={() => void handleSave()}>
                  {saving ? "Saving..." : "Save Verification"}
                </button>
                {msg && <span className="badge badge-ok">{msg}</span>}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
