# External Repository and API Verification

Verified on 2026-12-11 against the current official pages.

## Orus OCR

- Official V1 source: https://github.com/Orus-Research/Orus-OCR-V1.0
- The upstream repository documents CPU ONNX inference, Bangla/English mixed handwriting, line confidences, and the expected training scripts under `orus/`.
- The requested V1 Hugging Face repository was inaccessible during automated download. The active local fallback is recorded in `models/orus/manifest.json` as `mhabrar/Orus-OCR-V0` / `Orus-OCR-0.1-alpha`.
- The application derives the reported version from that manifest so results cannot be mislabeled as V1.

## GraDeT-HTR

- Official source: https://github.com/mahmudulyeamim/GraDeT-HTR
- Paper: https://arxiv.org/abs/2509.18081
- The official README confirms the grapheme tokenizer, decoder-only transformer, sample training flow, and inference command.
- Official recognition weights and full synthetic data require an email request and are limited to academic/research use. The local adapter and compact smoke trainer are therefore verified, but no official pretrained accuracy is claimed.

## Cloud Routing Policy

- OpenRouter is the only cloud service exposed by application routing, API health/usage, configuration, dashboard controls, setup scripts, and benchmarks.
- Direct Gemini and NVIDIA access is disabled. Their adapter modules remain only for isolated compatibility tests and are not constructed by the application.
- OpenRouter requires explicit per-request consent, disabled offline mode, HTTPS `openrouter.ai` endpoint allowlisting, ZDR, denied provider data collection, and an atomically reserved quota slot for every outbound attempt.
