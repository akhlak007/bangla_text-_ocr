# License, Attribution & Usage Compliance Notices

This project integrates open-source code, pretrained models, and research datasets. Review and comply with each upstream component's license before commercial deployment or redistribution.

## 1. OCR Engines & Upstream Code

| Component | Source | License | Commercial Use | Notes & Restrictions |
|---|---|---|---|---|
| **Orus-OCR-V1.0 (Code / requested candidate)** | https://github.com/Orus-Research/Orus-OCR-V1.0 | MIT License (Non-Commercial) | **No** | Integrated source code; official V1 weights were not accessible in this run. |
| **Orus-OCR-0.1 (active weights)** | https://huggingface.co/mhabrar/Orus-OCR-V0 | MIT License (Non-Commercial) + Indra restrictions | **No** | Active local fallback recorded in `models/orus/manifest.json`; results and reports must identify this version. |
| **Orus-OCR-V1.0 (optional weights)** | https://huggingface.co/orus-research/Orus-OCR-V1.0 | Orus-OCR Model Licence + Indra OCR Open RAIL-M | **No** | Use only after access succeeds and retain its upstream license. |
| **Indra OCR (`indra-ocr` package)** | PyPI `indra-ocr` | Apache 2.0 | Yes (code) | Python package is Apache 2.0. |
| **Indra OCR (`det.onnx`, `rec.onnx`)** | https://huggingface.co/datalab-to/indra-ocr | Indra OCR AI Pubs Open RAIL-M (modified) | Restricted | Must comply with Open RAIL-M use restrictions. |
| **GraDeT-HTR (Code)** | https://github.com/mahmudulyeamim/GraDeT-HTR | MIT License | Yes (code) | Copyright (c) 2025 Md. Mahmudul Hasan. |
| **GraDeT-HTR (Weights & Synthetic Data)** | Author request (`mahmudulyeamim@gmail.com`) | Academic / Research Only | **No** | Not publicly hosted; requires email request and explicit citation. |
| **bengali_word_ocr (Code & SavedModel)** | https://github.com/QuwsarOhi/bengali_word_ocr | No explicit repository license found | **Do not assume permission** | Research implementation of the NCCC 2021 paper; obtain permission before redistribution or commercial use. Model was trained on non-commercial BanglaWriting data. |
| **BN-DRISHTI (YOLOv5 detection weights)** | https://huggingface.co/crusnic/BN-DRISHTI | Check upstream repo / YOLOv5 GPL-3.0 | Restricted | YOLOv5 upstream uses GPL-3.0. |
| **GlyphScribe** | https://github.com/tahsinchoudhury/GlyphScribe | MIT License | Yes (with font check) | Verify individual `.ttf` font licenses under `bangla_fonts/hw/` before commercial distribution. |

## 2. Datasets

| Dataset | Source | License | Training Eligibility | Notes |
|---|---|---|---|---|
| **BN-HTRd** | https://data.mendeley.com/datasets/743k6dm543/4 | **CC BY 4.0** | Yes (with attribution) | Document-level Bangla HTR benchmark. |
| **BanglaWriting** | https://data.mendeley.com/datasets/r43wkvdk4w/1 | **CC BY-NC 3.0** | Non-commercial only | Contains non-commercial clause (`NC`). Do not include in commercial-only training mixes. |
| **BN-HTRd_Splitted** | https://huggingface.co/datasets/shaoncsecu/BN-HTRd_Splitted | Gated HF repo / BN-HTRd derived | Research / check HF terms | Requires accepting gated terms on Hugging Face. |
| **bengali-handwritten-text** | https://huggingface.co/datasets/ashrafulsohan/bengali-handwritten-text | Check HF dataset card | Verify card on download | Inspect dataset card before inclusion. |
| **Bangla_OCR_Hand_writing (`rupom`)** | https://huggingface.co/datasets/rupomkhondaker/Bangla_OCR_Hand_writing | Unspecified on HF | **Benchmark-only (isolated)** | 221 handwritten line images; kept strictly out of training splits to avoid leakage. |
| **OCR-Bench1000-Bengali** | https://huggingface.co/datasets/meharuhanzz/OCR-Bench1000-Bengali | **MIT** | **Benchmark-only (isolated)** | Kept isolated as held-out evaluation benchmark. |
| **Tagore *Lekhan* Sample** | `Orus-OCR-V1.0/examples/tagore_lekhan.jpg` (Wikimedia Commons) | Public Domain | Benchmark / Demo | Mixed Bangla + English handwritten poem page. |

## 3. Cloud APIs

- **OpenRouter Vision**: The only application cloud route. Subject to OpenRouter and selected model-provider terms, explicit consent, quota limits, ZDR, and denied provider data collection.
- Direct NVIDIA and Gemini API routes are disabled by application policy.

## 4. Citation Attributions

- Active benchmark weights: Orus-OCR-0.1-alpha — https://huggingface.co/mhabrar/Orus-OCR-V0
- Requested/integrated successor code: Orus-OCR-1.0-alpha — https://github.com/Orus-Research/Orus-OCR-V1.0
- GraDeT-HTR & GlyphScribe (Hasan, Choudhury, Hasan, Khan, EMNLP 2025 System Demonstrations, DOI: `10.18653/v1/2025.emnlp-demos.52`)
- Bengali Word OCR (Safir, Ohi, Mridha, Monowar, Hamid, NCCC 2021, DOI: `10.1109/NCCC49330.2021.9428809`)
- Indra OCR (Datalab) — https://huggingface.co/datalab-to/indra-ocr
