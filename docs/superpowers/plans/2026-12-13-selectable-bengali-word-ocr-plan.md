# Selectable Bengali Word OCR Implementation Plan

1. Add failing pipeline tests for supported local-engine selection, invalid selectors, provenance, and engine isolation.
2. Extend `HybridOCRPipeline` with a Bengali engine dependency, central `SUPPORTED_LOCAL_ENGINES`, and `local_engine` dispatch while preserving Orus defaults and OpenRouter routing.
3. Add failing reusable-package tests, then expose configuration and per-call selection through `RecognitionConfig` and `BanglaHTR` health reporting.
4. Add failing FastAPI tests, then construct/register the Bengali engine, expose health, and forward validated `local_engine` values through single and batch OCR.
5. Add failing frontend/build expectations, then add the Playground selector and multipart request field.
6. Run a real offline SavedModel smoke inference on a local dataset sample and correct compatibility issues without modifying upstream weights.
7. Update README, architecture, status, and audit documentation.
8. Run focused tests, the full Python suite, frontend production build, benchmark/release verification as applicable, and final read-only code review.

Constraints: Orus remains default; no automatic local fallback; no direct Gemini/NVIDIA API; preserve existing uncommitted work; do not copy or modify dataset sources.
