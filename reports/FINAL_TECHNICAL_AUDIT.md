# Final Technical Audit — Adaptive Hybrid Bangla HTR

Audit date: 2026-12-12

## Verdict

The repository is a working, installable local-first HTR system with selectable Orus and Bengali Word OCR CPU engines, preprocessing, Bengali verification, OpenRouter-only optional cloud routing, human correction storage, smoke fine-tuning, a FastAPI backend, and a built React dashboard.

It is **not accuracy-qualified for production handwriting workloads**. The active public model is Orus-OCR-0.1-alpha, not V1, and measured CER varies substantially by dataset. Full production qualification requires accessible V1 or improved fine-tuned weights, larger representative held-out sets, official GraDeT weights if it is to be compared, and user-authorized live cloud evaluation.

## Verified Evidence

- Python: full pytest suite passes, including real local-model REST inference, public-package/CLI behavior, database/HITL safeguards, OpenRouter cloud mocks, OpenRouter-only routing policy, preprocessing, metrics, active-model provenance, and both smoke trainers.
- Packaging: editable installation, wheel build, and isolated installation of the wheel with real Orus inference pass. The required Orus runtime and license are included in the wheel.
- Frontend: TypeScript and Vite production build pass (37 modules).
- Benchmark: real offline Orus evaluation completed on four local test groups plus the Tagore mixed page; all measured rows had zero execution failures.
- Calibration: a mode-stratified set of 40 validation samples (17 line, 23 page) using production preprocessing recommends `conf_low=0.70` and `conf_high=0.85`.
- Preprocessing: 40 labeled line samples showed `raw` CER 0.4544 versus `safe_hybrid` CER 0.5312; default `auto` now uses raw for line mode and safe hybrid for page mode.
- Local dataset import: the user-supplied BanglaWriting archives produced 3,007 writer/page-disjoint line samples under the non-commercial CC BY-NC 3.0 boundary.
- Full BN-HTRd import: 14,113 usable lines from 148 writers were indexed without copying; the 9,520/2,030/2,563 train/validation/test split has no writer overlap. One mislabeled workbook was quarantined and three missing-image annotations were excluded with an audit trail.
- Training: Orus CPU smoke fine-tuning produced PT checkpoints and a 4.27 MB ONNX export with 1.0 argmax parity. Compact GraDeT smoke training produced a loadable checkpoint. These are functional artifacts, not accuracy-qualified models.
- Selectable local engine: the cloned `bengali_word_ocr` DenseNet121 + BiGRU SavedModel loaded through TensorFlow and completed real offline word and reusable-pipeline inference; it is available through Python, FastAPI, CLI, and Playground while Orus remains default.

Primary evidence files:

- `reports/baseline_results.csv`
- `reports/benchmark_metadata.json`
- `reports/baseline_report.md`
- `reports/error_analysis.md`
- `reports/preprocessing_benchmark.csv`
- `reports/preprocessing_benchmark.md`
- `reports/calibration_report.md`
- `reports/orus_smoke_summary.json`
- `reports/gradet_smoke_summary.json`
- `reports/TEST_EVIDENCE_FULL.md`
- `reports/release_verification_full.json`

## Accuracy and Performance Findings

The latest 10-sample-per-set run (`reports/baseline_results.csv`) used active `Orus-OCR-0.1-alpha` weights identified by manifest and SHA-256. Selected shipped-mode results:

| Set | Mode | Samples | CER | WER | Mean latency |
|---|---|---:|---:|---:|---:|
| Rupom held-out handwriting | line | 10 | 0.3255 | 0.5524 | 24.14 ms |
| Degraded low-quality copies | line | 10 | 0.2848 | 0.4607 | 32.17 ms |
| Ashraful Sohan test pages | page | 10 | 0.2205 | 0.6603 | 343.17 ms |
| GlyphScribe unseen fonts | line | 10 | 0.7556 | 1.0500 | 15.47 ms |
| Tagore mixed page | page | 1 | 0.2020 | 0.4651 | 436.71 ms |

These small samples validate function and expose weaknesses; they are not sufficient for a general population accuracy claim. CER/WER above 1.0 is mathematically possible when insertions exceed reference length.

## Deliverable Matrix

| # | Requested deliverable | Status | Evidence / boundary |
|---:|---|---|---|
| 1 | Complete working source | Implemented | Source modules, tests, release verification |
| 2 | Local OCR inference | Implemented | Orus 0.1 default plus selectable Bengali Word OCR; real local inference and API-selection tests |
| 3 | NVIDIA integration | Disabled by policy | Not exposed by routing, API health/usage, dashboard, or benchmarks |
| 4 | Gemini integration | Disabled by policy | Not exposed by routing, API health/usage, dashboard, or benchmarks |
| 5 | Hybrid OCR pipeline | Implemented | Confidence/quality routing, OpenRouter-only allowlist, privacy gate, cache, quota, fallback tests |
| 6 | Dataset preparation | Implemented | Acquisition, manifests, split/leakage controls, dataset report |
| 7 | Training/fine-tuning scripts | Implemented | Orus trainer and GraDeT compact smoke trainer |
| 8 | Colab/Kaggle notebooks | Implemented | Three generated notebooks under `notebooks/` |
| 9 | Verified feedback system | Implemented | SQLite review/consent/training-eligibility guards and tests |
| 10 | FastAPI backend | Implemented | OCR, batch, verify, feedback, metrics, datasets, models, training endpoints |
| 11 | Web dashboard | Implemented | Seven React pages; production build passes |
| 12 | Benchmark reports | Implemented | CSV, Markdown, metadata, charts, errors, preprocessing report |
| 13 | Test evidence | Implemented | Full and lightweight verification reports |
| 14 | Model checkpoints | Smoke-complete | CPU checkpoints/ONNX in ignored `runs/`; full GPU model externally blocked |
| 15 | Installation instructions | Implemented | Root `README.md`, setup/start scripts |
| 16 | License/attribution | Implemented | `LICENSE_NOTICES.md` and upstream licenses |
| 17 | Manual action checklist | Implemented | `USER_ACTION_REQUIRED.md` |
| 18 | Final technical audit | Implemented | This document |
| 19 | Reusable Python module | Implemented | Installable `adaptive_bangla_htr` package, `bangla-htr` CLI, and isolated wheel inference |

## Security and Privacy

- Offline mode is now the default in code, YAML, and `.env.example`.
- Cloud calls require offline mode to be disabled, explicit per-request allowance, credentials, and quota availability.
- OpenRouter additionally requires Zero Data Retention and denies provider data collection on every request; its endpoint is pinned to HTTPS on `openrouter.ai` so credentials cannot be redirected, and empty/truncated completions are rejected instead of being cached as text.
- Exposed keys are never stored by the project; usage accounting counts real outbound attempts (including retries) while excluding locally rejected requests.
- Operational offline-mode changes, model activation, and training control require the admin token.
- Feedback review/listing, stored feedback images, model management, and training controls require the admin token. Public submissions cannot set review, consent, or training-eligibility state.
- CORS uses an explicit trusted-origin allowlist instead of a wildcard.
- Model activation validates and loads a candidate before changing persistent or live active state, and unsupported GraDeT activation is rejected.
- API keys are read from environment variables and are not returned by health endpoints.
- Raw datasets, local databases, uploaded images, model binaries, environments, caches, and secrets are excluded from Git.

## Remaining External Blockers

1. V1 Hugging Face weights: authenticate/accept access if the official repository requires it, then rerun `scripts/download_models.py` and benchmark again.
2. GraDeT official weights: request research access from the authors before accuracy comparison.
3. OpenRouter live measurements: revoke the exposed key, supply a new user-owned key only in `.env`, and explicitly opt in; review provider data-use terms first.
4. Gated Hugging Face datasets: accept source terms if those additional benchmark sources are needed.
5. Full fine-tuning: authorize a Colab/Kaggle GPU runtime and use the supplied notebooks.
6. Human quality review: verify representative corrections and held-out transcriptions before any deployment decision.

## Reproduction

```powershell
.\.venv\Scripts\python.exe scripts\verify_release.py --full --benchmark-samples 10
```

The command regenerates test, packaging, frontend, benchmark, calibration, preprocessing, and smoke-training evidence without making live cloud calls.
