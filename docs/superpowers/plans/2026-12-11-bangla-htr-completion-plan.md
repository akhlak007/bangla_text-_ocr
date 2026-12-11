# Bangla HTR Completion Implementation Plan

## Goal

Finish every unblocked master-prompt deliverable, verify each claim with reproducible evidence, and leave externally gated work explicitly documented.

## Task 1: Establish a Reusable Package Contract

- Add a stable `adaptive_bangla_htr` package that exposes configuration, a local/hybrid recognizer, result types, and package version.
- Reuse `Preprocessor` and `HybridOCRPipeline`; do not duplicate recognition logic.
- Support paths, bytes, PIL/OpenCV-compatible arrays, page/line mode, preprocessing presets, offline/cloud controls, and structured dictionary results.
- Correct `pyproject.toml` metadata, runtime dependencies, package discovery, and CLI entry points.
- Add tests for package import, line/page calls, invalid input, and offline defaults.

## Task 2: Close API and Operational Test Gaps

- Extend API tests across datasets, feedback listing, model activation authorization/rollback, offline toggle, batch limits, and training status/cancellation.
- Add an end-to-end local test using the real downloaded Orus model when assets are present.
- Validate Windows setup/start scripts and prevent silent missing-dependency or missing-model failures.
- Fix only defects demonstrated by these tests.

## Task 3: Make Evidence Generation Deterministic

- Audit benchmark sample loading and ground-truth parsing.
- Ensure benchmark output includes model identity, hashes/manifests, sample counts, skips/failures, hardware, preprocessing preset, latency, CER/WER/GER/conjunct metrics, and explicit unavailable-engine records.
- Generate both machine-readable and Markdown outputs from real local runs.
- Run confidence calibration if labeled predictions are sufficient; otherwise generate an explicit blocked result.
- Run CPU Orus and GraDeT smoke training and retain small evidence summaries/checkpoint metadata while keeping large binaries ignored.

## Task 4: Complete Documentation and Packaging

- Add the missing root README with clean Windows setup, installation, offline inference, Python usage, API/dashboard use, tests, benchmark, calibration, training, privacy, licensing, and troubleshooting.
- Update architecture, dataset, license, and user-action documents only where live evidence differs.
- Add a reproducible evidence command/script so verification is repeatable.

## Task 5: Final Audit and Verification

- Run package build/install and clean import smoke checks.
- Run all Python tests and the frontend production build.
- Run real offline OCR, API end-to-end, benchmark, calibration, and smoke-training commands.
- Produce `reports/TEST_EVIDENCE.md`, benchmark artifacts, and `reports/FINAL_TECHNICAL_AUDIT.md`.
- Map all nineteen deliverables to a file, command result, generated artifact, or external blocker.
- Check Git status for secrets, databases, environments, datasets, upstream clones, and large model binaries before final commits.

## Completion Boundary

Live cloud calls, gated datasets, official GraDeT weights, human transcription verification, and full GPU fine-tuning are included only when the required external access already exists. No fake outputs or scores will substitute for them.
