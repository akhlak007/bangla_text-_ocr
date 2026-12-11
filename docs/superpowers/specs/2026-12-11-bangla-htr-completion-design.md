# Adaptive Hybrid Bangla HTR Completion Design

## Purpose

Complete every currently unblocked deliverable in the master prompt without replacing the substantial working implementation already present. The completion pass must distinguish verified behavior from aspirational behavior: every successful claim must be backed by source inspection, an automated test, a real command result, or a generated benchmark artifact. Work that requires credentials, gated assets, author approval, human transcription, or a GPU runtime must remain explicitly blocked and documented rather than simulated.

## Current Baseline

The workspace already contains:

- CPU-compatible Orus OCR inference and an optional GraDeT adapter.
- Image preprocessing, confidence-based hybrid routing, Gemini and NVIDIA adapters, and Bengali verification metrics.
- SQLite-backed feedback, review, model registry, and training-job state.
- FastAPI endpoints and a seven-page React/TypeScript dashboard.
- Dataset acquisition, smoke training, evaluation, calibration, and notebook-generation scripts.
- Downloaded public Orus artifacts and local public/synthetic datasets.
- Fourteen passing Python tests and a successful production frontend build as of 2026-12-11.

Known gaps include absent final benchmark artifacts, incomplete installation/package documentation, no final technical audit, limited end-to-end evidence, and no full GPU-trained checkpoint. The workspace is not currently a Git repository.

## Chosen Approach

Use an evidence-first gap-closure pass. Preserve the existing architecture and improve only code that directly blocks correctness, reproducibility, observability, or a required deliverable. Do not perform a broad rewrite or claim improved recognition accuracy without a labeled held-out benchmark.

## System Architecture

The production path remains local-first:

1. Accept a line image, page image, or batch through the Python API or FastAPI.
2. Validate and preserve the original input, then apply the selected non-destructive preprocessing preset.
3. Run local Orus recognition on CPU. GraDeT remains optional until compatible official weights are supplied.
4. Calibrate confidence and inspect image quality, output validity, and optional engine disagreement.
5. Route to an enabled cloud provider only when offline mode is disabled, the caller allows cloud processing, privacy consent permits it, a key is configured, and quota/cache controls allow the request.
6. Return verbatim NFC text plus safely normalized text, line metadata, confidence, warnings, routing provenance, and timing.
7. Store human corrections separately. Only reviewed, explicitly consented, training-eligible samples can enter fine-tuning manifests.

Orus remains the default production engine because it is runnable on the available CPU and memory. GraDeT is treated as a research comparison path rather than silently substituting random or unavailable weights.

## Completion Workstreams

### 1. Audit and Correctness

- Trace each master-prompt requirement to its implementation, verification evidence, blocker, or intentional exclusion.
- Exercise the Python interface, API endpoints, database lifecycle, frontend build, scripts, and startup flow.
- Fix defects found by those checks while preserving existing public interfaces unless a change is required for correctness.
- Add regression tests for every corrected defect and for important uncovered end-to-end paths.

### 2. Benchmark and Model Evidence

- Run a real, labeled held-out benchmark using only locally available benchmark data with usable ground truth.
- Record dataset identity, sample count, engine/model hash or manifest identity, preprocessing preset, hardware, latency, CER, WER, grapheme error rate, conjunct error rate, and failure counts.
- Compare only engines that have valid pretrained weights. An unavailable GraDeT checkpoint must be reported as unavailable, not assigned a fabricated score.
- Run confidence calibration when sufficient labeled predictions exist and save the calibration inputs, method, and output threshold recommendations.
- Run CPU smoke training and save a small checkpoint/export as functional evidence. Label it clearly as a smoke artifact, not a production-quality model.
- If local benchmark labels are invalid or absent, produce a machine-readable blocked report stating exactly why a score cannot be computed.

### 3. Packaging and Operations

- Complete the reusable Python package surface with a documented, stable entry point for line/page recognition.
- Ensure editable installation and import work from a clean project environment.
- Add a root README with Windows-first setup, offline inference, API, dashboard, benchmark, training, testing, configuration, privacy, licensing, and troubleshooting commands.
- Validate startup scripts and environment-variable handling without exposing secrets.
- Add generated artifacts only when they are small and meaningful. Keep environments, raw datasets, runtime databases, large model files, upstream clones, and secrets ignored.

### 4. API and Dashboard Validation

- Verify health, OCR, batch OCR, verification, feedback review, datasets, metrics, model management, API usage, offline-mode, and training-job flows.
- Confirm upload validation, corrupt-image handling, batch limits, authorization checks, cloud fallback behavior, and local-only operation.
- Verify all dashboard pages build against the documented API contract and clearly show unavailable/blocked states rather than fake data.

### 5. Documentation and Final Audit

- Generate benchmark and test-evidence reports from actual runs.
- Produce a final requirement matrix covering all master-prompt deliverables.
- Update the manual-action checklist so it contains only genuinely unavoidable actions.
- Reconcile license and attribution notes with the exact locally used code, models, datasets, and font assets.
- Document residual risks, accuracy limitations, privacy behavior, hardware constraints, and the precise next steps for gated data, API keys, GraDeT weights, and full GPU training.

## Data and Error Handling

- Never overwrite original images or original transcriptions.
- Keep training, validation, test, and benchmark-only sources isolated; preserve writer/page/font grouping where metadata permits.
- Normalize Unicode safely while retaining a verbatim NFC output.
- Reject empty, oversized, unsupported, or corrupt uploads with actionable errors.
- Cloud timeouts, quota errors, missing credentials, and provider failures must degrade to local output.
- Training jobs must expose failed/cancelled state and diagnostics; no UI or API may manufacture progress.
- Generated reports must identify skipped samples and reasons so aggregate metrics remain auditable.

## Testing and Acceptance Criteria

Completion requires:

- All existing and new Python tests pass.
- The frontend production build succeeds.
- Package installation and a clean import/inference smoke check succeed.
- A local API end-to-end smoke run succeeds without cloud keys.
- A real benchmark command completes and produces machine-readable and human-readable artifacts, or produces a specific blocked artifact when labels are unusable.
- CPU smoke training produces a loadable checkpoint and ONNX export, clearly marked non-production.
- Documentation commands are executed where practical and match observed behavior.
- No secrets, large datasets, runtime databases, environments, or unintended model binaries are committed.
- The final audit maps all nineteen requested deliverables to evidence or an external blocker.

Full production accuracy, cloud-provider live calls, gated dataset acquisition, official GraDeT evaluation, and full GPU fine-tuning are not acceptance requirements when their required external access is unavailable. They remain documented follow-up actions.

## Version-Control Strategy

Initialize a local Git repository for the project. Retain the existing ignore policy for environments, caches, raw/processed datasets, runtime storage, upstream clones, and large weights. Commit the approved specification separately, then use focused commits for implementation and evidence where practical.

## Final Handoff

The final report will state what was implemented, exact commands and results, benchmark scope and limitations, generated checkpoint status, remaining blockers, and the minimum user actions needed to unlock cloud evaluation or full GPU training.
