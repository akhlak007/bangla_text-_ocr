# Implementation Status

Last verified: 2026-12-13

## Component Status

| Area | Status | Notes |
|---|---|---|
| Hardware & Environment Inspection | Complete | Windows 11, AMD Ryzen 5 5625U (CPU-only, 7.34 GiB RAM), Python 3.12.10, Node v24.19.0 |
| Preprocessing Engine (`preprocessing/`) | Complete | EXIF fix, resize, grayscale, contrast, CLAHE, denoise, shadow removal, adaptive threshold, deskew, perspective dewarp, region/line segmentation, quality assessment, `auto` preset routing |
| Local OCR — Orus (`engines/orus_engine.py`) | Operational (Offline CPU) | Runs `Orus-OCR-0.1-alpha` + Indra `det.onnx` (`orus-research/Orus-OCR-V1.0` weights returned `401 Unauthorized` on HF) |
| Local OCR — Bengali Word OCR | Operational (Selectable Offline CPU) | `QuwsarOhi/bengali_word_ocr` DenseNet121 + BiGRU SavedModel, 71-character vocabulary, selectable in Python/API/Playground; real TensorFlow smoke inference passed |
| Local OCR — GraDeT-HTR (`engines/gradet_engine.py`) | Integrated (Weights Gated) | `OfflineBnGraphemizer` + `DTrOCRLMHeadModel` compatibility verified; official weights require email approval (`mahmudulyeamim@gmail.com`) |
| Cloud Route (`engines/`) | Implemented & Mock-Tested | OpenRouter-only application policy with ZDR + no data collection, HTTPS host allowlist, retry quota accounting, and empty/truncated response rejection; live calls await a replacement user key |
| Hybrid Router (`engines/hybrid_router.py`) | Complete | Confidence/quality/garbled triggers, strict privacy & offline-mode defaults, OpenRouter-only allowlist, local fallback on cloud errors |
| Bengali Verification (`verification/bengali_text.py`) | Complete | NFC verbatim & safe normalized modes, akshara grapheme/conjunct metrics, CER/WER/GER, alignment, `[UNREADABLE]` flagging |
| Dataset Pipeline (`scripts/acquire_datasets.py`) | Complete | Full `BN-HTRd` (14,113 validated lines, 148 writer-disjoint writers, CC BY 4.0), `BanglaWriting` (3,007 lines), `ashrafulsohan` (477), `rupom` (221 benchmark), `GlyphScribe` (120), `GraDeT sample_train` (10) |
| Training & Notebooks (`training/`, `notebooks/`) | Smoke-Tested | CPU smoke trainers for Orus (with ONNX export parity check) and compact GraDeT; full GPU notebooks under `notebooks/` |
| FastAPI Backend & Python Package (`backend/`, `adaptive_bangla_htr/`) | Complete | All 11+ REST endpoints, token-protected admin/review/training routes, installable wheel + `bangla-htr` CLI |
| React + TypeScript Dashboard (`frontend/`) | Built & Wired | 7 pages (Playground, Correction Studio, Dataset Manager, Training, Evaluation, API Monitor, Model Management) |
| Benchmarks & Release Verification (`reports/`, `scripts/verify_release.py`) | Complete | Baseline CSV/MD/charts, preprocessing benchmark, confidence calibration, smoke summaries, full verification reports |
