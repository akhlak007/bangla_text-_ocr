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

## NVIDIA Nemotron 3.5 Parse

- Official model/API page: https://build.nvidia.com/nvidia/nemotron-3.5-parse/apireference
- Current page identifies it as a free endpoint for extracting text, tables, and document layout from page images.
- NVIDIA states that trial inputs/outputs may be recorded and warns against confidential or personal data. The adapter therefore remains opt-in and blocked by offline/privacy policy unless the caller explicitly allows cloud use.
- Live validation is blocked until the user supplies `NVIDIA_API_KEY`; request/response, retry, quota, cache, and fallback behavior are covered by mocked tests.

## Google Gemini

- Current models: https://ai.google.dev/gemini-api/docs/models
- Image input: https://ai.google.dev/gemini-api/docs/image-understanding
- Pricing and free-tier terms: https://ai.google.dev/gemini-api/docs/pricing
- `gemini-2.5-flash` is deprecated for new selection. Current preferred discovery order is `gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-4-hydrogen`, then `gemini-3.6-flash`.
- The official pricing page currently lists free-tier text/image input for the preferred Flash models. Availability is still discovered dynamically through `models.list()` because model access and quotas vary by account and can change.
- Live validation is blocked until the user supplies `GEMINI_API_KEY`; discovery, request, cache, quota, and fallback behavior are covered by mocked tests.
