# System Architecture — Adaptive Hybrid Bangla HTR

## Overview

The system is designed as a **local-first, privacy-preserving hybrid OCR pipeline** tuned for Bengali, English, and code-mixed handwriting on CPU-constrained hardware while supporting GPU fine-tuning and optional OpenRouter fallback.

## Pipeline Stages

1. **Image Ingestion & Preprocessing (`preprocessing/pipeline.py`)**:
   - Preserves the raw original image (`original_bgr`) unmodified.
   - Fixes EXIF rotation tags, resizes oversized photos (`max_dimension=2400`), estimates and corrects mild skew (`deskew_image`), and evaluates objective image quality (Laplacian sharpness, p5–p95 contrast span, 4x4 grid shadow unevenness).
   - Provides benchmarked presets (`raw`, `safe_hybrid`, `scan_enhance`, `photo_cleanup`, `aggressive_binary`), keeping destructive thresholding off by default for neural line recognizers.
2. **Primary Local OCR (`engines/orus_engine.py`)**:
   - Uses the locally installed Orus release and derives its reported version from `models/orus/manifest.json`. The currently downloaded public fallback is `Orus-OCR-0.1-alpha` (`orus_rec.onnx`, 1.06M-parameter CTC recognizer, ~4.27 MB) plus the Indra `det.onnx` line detector, picture-region classifier, handwriting classifier, and character language model.
   - The requested V1 repository and integration remain supported, but results are never labeled V1 unless its manifest confirms those weights are active.
   - Operates 100% offline from `models/orus/` once downloaded.
3. **Secondary Local Engine (`engines/gradet_engine.py`)**:
   - Integrates `GraDeT-HTR` (`DTrOCRLMHeadModel` decoder-only transformer + `OfflineBnGraphemizer` 1,296-grapheme trie tokenizer).
   - Ready for local smoke runs and user-supplied or author-approved weights.
4. **Selectable Bengali Word OCR (`engines/bengali_word_ocr_engine.py`)**:
   - Wraps the local `QuwsarOhi/bengali_word_ocr` DenseNet121 + BiGRU CTC SavedModel through TensorFlow's legacy graph loader.
   - Is selectable as `bengali_word_ocr` for word-oriented Bengali line/page recognition; Orus remains the default and no automatic substitution occurs.
5. **Confidence Calibration & Hybrid Routing (`engines/hybrid_router.py`)**:
   - Evaluates local calibrated line confidences (`conf_low=0.65`, `conf_high=0.85`), quality warnings, empty/garbled character detection, and optional cross-engine disagreement.
   - Invokes only the OpenRouter adapter when `offline_mode=false`, `allow_cloud=true`, privacy checks pass, and atomically reserved RPM/RPD limits plus the SHA-256 cache allow.
   - Falls back cleanly to local output on any cloud error (`429`, `5xx`, timeout, missing key).
6. **Verification & HITL Learning (`verification/bengali_text.py`, `backend/database.py`)**:
   - Outputs both `verbatim` (NFC Unicode only) and `normalized` (safe whitespace/danda cleanup without altering names or digits).
   - Computes CER, WER, Grapheme Error Rate, and Bengali Conjunct Error Rate.
   - Stores human corrections in SQLite (`backend/storage/bangla_htr.db`) with explicit consent and training-eligibility gates before entering fine-tuning (`training/orus_trainer.py`).
7. **REST API & Web Workbench (`backend/app.py`, `frontend/`)**:
   - FastAPI backend serving interactive Swagger UI (`/docs`), OCR endpoints, HITL review, model version management/rollback, and the built React + TypeScript workbench.
