# Baseline Multi-Engine OCR Benchmark Report

All measurements below were executed directly on local hardware (`AMD Ryzen 5 5625U`, CPU-only, 7.34 GiB RAM) using actual downloaded models and held-out datasets.
Exact runtime and model hashes are recorded in `benchmark_metadata.json`.

## Measured Results

| Engine | Dataset | Mode | Samples | Failures | Status | CER | WER | Grapheme ER | Conjunct ER | Exact Match | Latency (ms) | Peak RSS (MB) | API Calls/Doc |
|---|---|---|---:|---:|---|---|---|---|---|---|---|---|---:|
| Orus-OCR-0.1-alpha (shipped) | rupom_handwritten_lines | line | 10 | 0 | measured | 0.4243 | 0.6024 | 0.4485 | 1.0 | 0.0 | 23.11 | 147.7 | 0.0 |
| Orus-OCR-0.1-alpha (shipped) | low_quality_photo_lines | line | 10 | 0 | measured | 0.3596 | 0.6274 | 0.3826 | 1.0 | 0.0 | 24.03 | 148.6 | 0.0 |
| Orus-OCR-0.1-alpha (shipped) | ashrafulsohan_test_pages | page | 10 | 0 | measured | 0.2205 | 0.6603 | 0.2849 | 0.4697 | 0.0 | 300.05 | 331.9 | 0.0 |
| Orus-OCR-0.1-alpha (shipped) | glyphscribe_unseen_fonts | line | 10 | 0 | measured | 0.7579 | 1.0167 | 0.8127 | 1.0667 | 0.0 | 12.78 | 331.3 | 0.0 |
| Orus-OCR-0.1-alpha (shipped) | tagore_mixed_page | page | 1 | 0 | measured | 0.202 | 0.4651 | 0.1875 | 0.8889 | 0.0 | 383.49 | 309.9 | 0.0 |
| Orus-OCR-0.1-alpha (fast) | rupom_handwritten_lines | line | 10 | 0 | measured | 0.4556 | 0.6786 | 0.5 | 1.0 | 0.0 | 19.17 | 314.0 | 0.0 |
| Orus-OCR-0.1-alpha (fast) | low_quality_photo_lines | line | 10 | 0 | measured | 0.3896 | 0.6226 | 0.4236 | 0.9286 | 0.0 | 19.45 | 314.0 | 0.0 |
| Orus-OCR-0.1-alpha (fast) | ashrafulsohan_test_pages | page | 10 | 0 | measured | 0.1945 | 0.5721 | 0.2456 | 0.4848 | 0.0 | 239.16 | 391.6 | 0.0 |
| Orus-OCR-0.1-alpha (fast) | glyphscribe_unseen_fonts | line | 10 | 0 | measured | 0.8175 | 1.0 | 0.8465 | 1.0333 | 0.0 | 7.35 | 386.4 | 0.0 |
| Orus-OCR-0.1-alpha (fast) | tagore_mixed_page | page | 1 | 0 | measured | 0.196 | 0.4651 | 0.1827 | 0.8889 | 0.0 | 228.83 | 366.0 | 0.0 |
| GraDeT-HTR | ALL | word/line | 0 | 0 | blocked_requires_author_weights |  |  |  |  |  |  |  | 0 |
| NVIDIA Nemotron 3.5 Parse | rupom_budget_sample | line | 0 | 0 | skipped_no_api_key |  |  |  |  |  |  |  | 0 |
| Google Gemini Vision | rupom_budget_sample | line | 0 | 0 | skipped_no_api_key |  |  |  |  |  |  |  | 0 |

## Key Engineering Findings

- **Selected Production Local Engine**: `Orus-OCR-0.1-alpha` is verified operational offline on CPU at low memory footprint and provides per-line confidence scores plus Bangla+English+mixed detection.
- **GraDeT-HTR**: Adapter and `BnGraphemizer` are integrated, while official pretrained recognition weights are gated behind manual author email approval (`mahmudulyeamim@gmail.com`).
- **Cloud Providers**: NVIDIA Nemotron 3.5 Parse and Google Gemini Vision adapters are implemented and verified via mocked integration tests; live API measurements await user API keys (`NVIDIA_API_KEY` and `GEMINI_API_KEY`).