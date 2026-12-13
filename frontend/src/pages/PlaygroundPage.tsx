import { useEffect, useRef, useState } from "react";
import { fetchHealth, runOcr, submitFeedback } from "../api";
import type { OCRResponse } from "../types";

export function PlaygroundPage() {
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [mode, setMode] = useState<"page" | "line">("page");
  const [fast, setFast] = useState(false);
  const [preset, setPreset] = useState("auto");
  const [localEngine, setLocalEngine] = useState<"orus" | "bengali_word_ocr">("orus");
  const [isSensitive, setIsSensitive] = useState(true);
  const [allowCloud, setAllowCloud] = useState(false);
  const [forceCloud, setForceCloud] = useState(false);
  const [cloudProvider, setCloudProvider] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<OCRResponse | null>(null);
  const [viewMode, setViewMode] = useState<"verbatim" | "normalized">("verbatim");
  const [editableText, setEditableText] = useState("");
  const [imgDims, setImgDims] = useState<{ w: number; h: number }>({ w: 1, h: 1 });
  const [feedbackNotice, setFeedbackNotice] = useState<string | null>(null);
  const [serverOffline, setServerOffline] = useState<boolean | null>(null);

  useEffect(() => {
    let active = true;
    async function refreshServerMode() {
      try {
        const health = await fetchHealth();
        if (active) setServerOffline(Boolean(health.offline_mode));
      } catch {
        if (active) setServerOffline(null);
      }
    }
    void refreshServerMode();
    const timer = window.setInterval(refreshServerMode, 5000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, []);

  function selectFile(f: File) {
    setFile(f);
    setResult(null);
    setError(null);
    setFeedbackNotice(null);
    const url = URL.createObjectURL(f);
    setPreviewUrl(url);
  }

  async function handleRun() {
    if (!file) return;
    if (allowCloud && serverOffline) {
      setError(
        "Cloud processing is blocked by global Offline Mode. Disable Offline Mode in API Monitor first."
      );
      return;
    }
    setLoading(true);
    setError(null);
    setFeedbackNotice(null);
    try {
      const res = await runOcr({
        file,
        mode,
        fast,
        preset,
        allowCloud,
        isSensitive,
        forceCloud,
        cloudProvider: cloudProvider || undefined,
        localEngine,
      });
      setResult(res);
      setEditableText(
        viewMode === "verbatim" ? res.final_text_verbatim : res.final_text_normalized
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  function downloadFile(content: string, filename: string, mime: string) {
    const blob = new Blob([content], { type: mime });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  async function sendToCorrectionQueue(lineIdx: number) {
    if (!result) return;
    const line = result.lines[lineIdx];
    const cloudEntries = Object.entries(result.provenance.cloud || {});
    const firstCloud = cloudEntries[0];
    try {
      await submitFeedback({
        image_sha256: result.image_sha256,
        line_index: lineIdx,
        bbox: line ? line.bbox : null,
        local_prediction: line ? line.text : result.final_text_verbatim,
        cloud_prediction: firstCloud?.[1]?.text_verbatim ?? null,
        cloud_provider: firstCloud?.[0] ?? null,
        corrected_text: line ? line.text : editableText,
        source_model: String(result.provenance.local_primary?.model_version || "Orus-OCR"),
        dataset_license: "user-contributed",
      });
      setFeedbackNotice(`Queued line #${lineIdx + 1} for Human Correction Studio review.`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  const origH = result?.preprocessing?.processed_shape?.[0] || imgDims.h;
  const origW = result?.preprocessing?.processed_shape?.[1] || imgDims.w;

  return (
    <div>
      <div className="page-header">
        <div>
          <h2>OCR Playground</h2>
          <p>
            Local-first Bengali &amp; English handwriting recognition with preprocessing,
            confidence calibration, and optional gated cloud verification.
          </p>
        </div>
        {result && (
          <div className="row-flex">
            <button
              className="btn"
              onClick={() => downloadFile(editableText, "transcription.txt", "text/plain;charset=utf-8")}
            >
              Export TXT
            </button>
            <button
              className="btn"
              onClick={() =>
                downloadFile(
                  JSON.stringify({ ...result, edited_text: editableText }, null, 2),
                  "ocr_result.json",
                  "application/json"
                )
              }
            >
              Export JSON
            </button>
          </div>
        )}
      </div>

      <div className="card" style={{ marginBottom: 18 }}>
        <div
          className={`dropzone ${dragging ? "dragging" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            const dropped = e.dataTransfer.files?.[0];
            if (dropped) selectFile(dropped);
          }}
          onClick={() => fileRef.current?.click()}
        >
          <input
            ref={fileRef}
            type="file"
            accept=".png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff"
            style={{ display: "none" }}
            onChange={(e) => {
              const picked = e.target.files?.[0];
              if (picked) selectFile(picked);
            }}
          />
          <strong>{file ? file.name : "Drop a handwritten page or line image here, or click to select"}</strong>
          <div className="muted" style={{ marginTop: 6 }}>
            Supports PNG, JPG, WEBP, BMP, TIFF. Original image is preserved unmodified.
          </div>
        </div>

        <div className="grid-4" style={{ marginTop: 14 }}>
          <div>
            <label className="muted">Input Mode</label>
            <select value={mode} onChange={(e) => setMode(e.target.value as "page" | "line")}>
              <option value="page">Full Page (Line Detection)</option>
              <option value="line">Single Cropped Line / Word</option>
            </select>
          </div>
          <div>
            <label className="muted">Preprocessing Preset</label>
            <select value={preset} onChange={(e) => setPreset(e.target.value)}>
              <option value="auto">Auto (Raw Line / Safe Page)</option>
              <option value="safe_hybrid">Safe Hybrid (EXIF + Deskew)</option>
              <option value="raw">Raw (Minimal)</option>
              <option value="scan_enhance">Scan Enhance (Shadow + Contrast)</option>
              <option value="photo_cleanup">Photo Cleanup (Perspective + CLAHE)</option>
              <option value="aggressive_binary">Aggressive Binary Threshold</option>
            </select>
          </div>
          <div>
            <label className="muted">Local Engine</label>
            <select
              value={localEngine}
              onChange={(e) =>
                setLocalEngine(e.target.value as "orus" | "bengali_word_ocr")
              }
              aria-label="Local OCR engine"
            >
              <option value="orus">Orus OCR (Default)</option>
              <option value="bengali_word_ocr">Bengali Word OCR (DenseNet + GRU)</option>
            </select>
            <div className="muted" style={{ marginTop: 4, fontSize: 12 }}>
              Bengali Word OCR is a local word/line model. Character grids need cloud verification or a dedicated character classifier.
            </div>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 6, justifyContent: "center" }}>
            <label style={{ fontSize: 13 }}>
              <input type="checkbox" checked={fast} onChange={(e) => setFast(e.target.checked)} /> Fast CPU Mode
            </label>
            <label style={{ fontSize: 13 }}>
              <input type="checkbox" checked={isSensitive} onChange={(e) => setIsSensitive(e.target.checked)} /> Sensitive Document
            </label>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 6, justifyContent: "center" }}>
            <label style={{ fontSize: 13 }}>
              <input
                type="checkbox"
                checked={allowCloud}
                disabled={serverOffline === true}
                onChange={(e) => {
                  const checked = e.target.checked;
                  setAllowCloud(checked);
                  if (!checked) {
                    setForceCloud(false);
                    setCloudProvider("");
                  }
                }}
              /> Permit Cloud Fallback
            </label>
            <label style={{ fontSize: 13 }}>
              <input
                type="checkbox"
                checked={forceCloud}
                disabled={!allowCloud || serverOffline === true}
                onChange={(e) => setForceCloud(e.target.checked)}
              /> Force Cloud Verification
            </label>
          </div>
        </div>

        {serverOffline === true && (
          <div className="badge badge-danger" style={{ marginTop: 12 }}>
            Global Offline Mode is active. OpenRouter controls are disabled; change it in API Monitor.
          </div>
        )}

        <div className="row-flex" style={{ marginTop: 14 }}>
          <select
            value={cloudProvider}
            disabled={!allowCloud}
            onChange={(e) => setCloudProvider(e.target.value)}
            aria-label="Cloud provider"
            style={{ maxWidth: 240 }}
          >
            <option value="">Cloud: OpenRouter (Automatic)</option>
            <option value="openrouter">Cloud: OpenRouter</option>
          </select>
          <button className="btn btn-primary" disabled={!file || loading} onClick={handleRun}>
            {loading ? "Running OCR..." : "Recognize Handwriting"}
          </button>
          {error && <span className="badge badge-danger">{error}</span>}
          {feedbackNotice && <span className="badge badge-ok">{feedbackNotice}</span>}
        </div>
      </div>

      {(previewUrl || result) && (
        <div className="grid-2">
          <div className="card">
            <h3>Original Image &amp; Detected Line Regions</h3>
            {previewUrl && (
              <div className="preview-stage">
                <img
                  src={previewUrl}
                  alt="Uploaded document"
                  onLoad={(e) =>
                    setImgDims({
                      w: e.currentTarget.naturalWidth,
                      h: e.currentTarget.naturalHeight,
                    })
                  }
                />
                {result?.lines.map((ln, idx) => {
                  if (!ln.bbox || ln.bbox.length < 4 || origW <= 0 || origH <= 0) return null;
                  const [x0, y0, x1, y1] = ln.bbox;
                  return (
                    <div
                      key={idx}
                      title={`Line ${idx + 1}: ${ln.text} (conf=${ln.conf ?? "n/a"})`}
                      className={`bbox-overlay ${ln.uncertain ? "uncertain" : ""}`}
                      style={{
                        left: `${(x0 / origW) * 100}%`,
                        top: `${(y0 / origH) * 100}%`,
                        width: `${((x1 - x0) / origW) * 100}%`,
                        height: `${((y1 - y0) / origH) * 100}%`,
                      }}
                    />
                  );
                })}
              </div>
            )}
            {result && (
              <div className="muted" style={{ marginTop: 10 }}>
                Quality score: <strong>{result.preprocessing.quality.quality_score}</strong> | Skew:{" "}
                <strong>{result.preprocessing.skew_angle_deg}°</strong> | Regions:{" "}
                <strong>{result.preprocessing.text_regions.length}</strong> | Latency:{" "}
                <strong>{result.latency_ms.pipeline_total} ms</strong>
              </div>
            )}
          </div>

          <div className="card">
            <div className="row-flex" style={{ justifyContent: "space-between", marginBottom: 10 }}>
              <h3 style={{ margin: 0 }}>Editable Unicode Transcription</h3>
              <div className="row-flex">
                <button
                  className={`btn ${viewMode === "verbatim" ? "btn-primary" : ""}`}
                  onClick={() => {
                    setViewMode("verbatim");
                    if (result) setEditableText(result.final_text_verbatim);
                  }}
                >
                  Verbatim
                </button>
                <button
                  className={`btn ${viewMode === "normalized" ? "btn-primary" : ""}`}
                  onClick={() => {
                    setViewMode("normalized");
                    if (result) setEditableText(result.final_text_normalized);
                  }}
                >
                  Normalized
                </button>
              </div>
            </div>

            {result && (
              <div className="row-flex" style={{ marginBottom: 10 }}>
                <span className="badge badge-neutral">Source: {result.chosen_source}</span>
                <span className="badge badge-neutral">Script: {result.language}</span>
                {result.handwritten && (
                  <span className="badge badge-neutral">Handwritten: {result.handwritten}</span>
                )}
                <span
                  className={`badge ${
                    (result.mean_confidence ?? 0) >= 0.85
                      ? "badge-ok"
                      : (result.mean_confidence ?? 0) >= 0.65
                      ? "badge-warn"
                      : "badge-danger"
                  }`}
                >
                  Mean Conf: {result.mean_confidence !== null ? result.mean_confidence.toFixed(3) : "n/a"}
                </span>
                {result.needs_review && <span className="badge badge-warn">Needs Human Review</span>}
              </div>
            )}

            <textarea
              className="bengali-textarea"
              value={editableText}
              onChange={(e) => setEditableText(e.target.value)}
              placeholder="Recognized Bengali & English text will appear here..."
            />

            {result && result.lines.length > 0 && (
              <div style={{ marginTop: 14, maxHeight: 260, overflowY: "auto" }}>
                <div className="muted" style={{ marginBottom: 8 }}>
                  Line-level breakdown ({result.lines.length} lines)
                </div>
                {result.lines.map((ln, idx) => (
                  <div key={idx} className={`line-row ${ln.uncertain ? "uncertain" : ""}`}>
                    <div className="row-flex" style={{ justifyContent: "space-between" }}>
                      <span style={{ fontSize: 15 }}>{ln.display_text || ln.text}</span>
                      <div className="row-flex">
                        <span className="badge badge-neutral">
                          {ln.conf !== null ? `conf ${ln.conf.toFixed(2)}` : "no conf"}
                        </span>
                        <button className="btn" onClick={() => sendToCorrectionQueue(idx)}>
                          Review Line
                        </button>
                      </div>
                    </div>
                    {ln.uncertainty_reasons.length > 0 && (
                      <div className="muted" style={{ marginTop: 4 }}>
                        Flags: {ln.uncertainty_reasons.join(", ")}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
