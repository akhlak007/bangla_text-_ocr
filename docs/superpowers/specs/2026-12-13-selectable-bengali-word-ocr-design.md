# Selectable Bengali Word OCR Integration Design

Date: 2026-12-13

## Goal

Make the locally installed `QuwsarOhi/bengali_word_ocr` DenseNet121+BiGRU model a selectable OCR engine alongside Orus. Orus remains the default. The feature must work through the reusable Python interface, FastAPI single and batch endpoints, and React Playground without changing the OpenRouter-only cloud policy.

## Supported Choices

- `orus`: existing default local recognizer.
- `bengali_word_ocr`: offline TensorFlow recognizer backed by the cloned SavedModel and generated character vocabulary.

All public interfaces reject unknown local-engine identifiers with a clear validation error.

## Architecture

`HybridOCRPipeline` owns both local engines and selects one at the beginning of `process_image`. The selected engine becomes `local_primary`; routing triggers, optional OpenRouter verification, uncertainty analysis, chosen-source logic, and provenance operate on the selected result exactly as they currently operate on Orus output.

The Bengali engine receives the preprocessed image and requested mode. Its `word`, `line`, and `page` recognition paths remain encapsulated by `BengaliWordOCREngine`; callers do not perform model-specific segmentation.

GraDeT remains an optional secondary comparison engine and is independent of the primary selector.

## Python Interface

`RecognitionConfig` gains `local_engine: str = "orus"`. `BanglaHTR.recognize` gains an optional per-call `local_engine` override. Supported values are validated centrally so configuration, per-call use, and backend behavior stay consistent.

`BanglaHTR.health_check` reports both local engines and their readiness. Existing callers that do not provide a selector continue using Orus unchanged.

## FastAPI Interface

`AppState` constructs one lazy-loading `BengaliWordOCREngine` instance and supplies it to the shared pipeline. `/health` exposes its readiness.

`POST /ocr` and `POST /ocr/batch` accept a `local_engine` form field with default `orus`. Invalid values return HTTP 400 before inference. Runtime readiness failures—missing TensorFlow, weights, vocabulary, or incompatible model graph—return a clear request error without falling back silently to another local engine.

Request metrics and `chosen_source` record the actual selected engine.

## Dashboard

The Playground gains a Local Engine selector:

- Orus OCR (default)
- Bengali Word OCR (DenseNet121 + GRU)

The selected value is included in the multipart OCR request. The UI explains that Bengali Word OCR is local/offline and optimized for Bengali handwritten words and lines. Existing cloud controls remain separate and expose only OpenRouter.

## Failure Handling

- Unknown selector: validation error.
- Bengali engine not ready: explicit readiness error including the missing prerequisite.
- Model inference failure: returned as an OCR request error; no silent engine substitution.
- OpenRouter failure: existing conservative local-result fallback remains unchanged.
- Batch inference: an engine failure is isolated to the affected item using the existing per-item error format.

## Testing

- Pipeline unit tests prove each selector invokes only its intended local engine and preserves provenance.
- Invalid selectors are rejected by the pipeline, Python interface, and REST API.
- API tests verify single and batch forwarding plus `/health` visibility.
- A real offline smoke test loads the installed Bengali SavedModel and recognizes a local non-sensitive sample.
- Frontend TypeScript build verifies request and selector wiring.
- Existing OpenRouter policy, privacy, dataset, packaging, and release tests must continue passing.

## Documentation

Update the README, architecture document, implementation status, and technical audit with the selectable local-engine workflow, readiness requirements, and example Python/API usage. Clearly distinguish local engine selection from optional OpenRouter verification.

## Non-Goals

- Do not replace Orus as the default.
- Do not add automatic confidence-based fallback between Orus and Bengali Word OCR.
- Do not fine-tune or modify upstream weights.
- Do not re-enable direct Gemini or NVIDIA APIs.
