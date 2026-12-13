# Baseline Multi-Engine OCR Benchmark Report

All measurements below were executed directly on local hardware (`AMD Ryzen 5 5625U`, CPU-only, 7.34 GiB RAM) using actual downloaded models and held-out datasets.
Exact runtime and model hashes are recorded in `benchmark_metadata.json`.

## Measured Results

| Engine | Dataset | Mode | Preset | Samples | Failures | Status | CER | WER | Grapheme ER | Conjunct ER | Exact Match | Latency (ms) | Peak RSS (MB) | API Calls/Doc |
|---|---|---|---|---:|---:|---|---|---|---|---|---|---|---|---:|
| Orus-OCR-0.1-alpha (shipped) | rupom_handwritten_lines | line | raw | 10 | 0 | measured | 0.3255 | 0.5524 | 0.3505 | 0.8571 | 0.0 | 24.14 | 148.8 | 0.0 |
| Orus-OCR-0.1-alpha (shipped) | low_quality_photo_lines | line | raw | 10 | 0 | measured | 0.2848 | 0.4607 | 0.2993 | 0.7143 | 0.1 | 32.17 | 150.1 | 0.0 |
| Orus-OCR-0.1-alpha (shipped) | ashrafulsohan_test_pages | page | safe_hybrid | 10 | 0 | measured | 0.2205 | 0.6603 | 0.2849 | 0.4697 | 0.0 | 343.17 | 331.5 | 0.0 |
| Orus-OCR-0.1-alpha (shipped) | glyphscribe_unseen_fonts | line | raw | 10 | 0 | measured | 0.7556 | 1.05 | 0.8218 | 1.0333 | 0.0 | 15.47 | 331.5 | 0.0 |
| Orus-OCR-0.1-alpha (shipped) | tagore_mixed_page | page | safe_hybrid | 1 | 0 | measured | 0.202 | 0.4651 | 0.1875 | 0.8889 | 0.0 | 436.71 | 310.8 | 0.0 |
| Orus-OCR-0.1-alpha (fast) | rupom_handwritten_lines | line | raw | 10 | 0 | measured | 0.3439 | 0.6452 | 0.3743 | 0.9286 | 0.0 | 20.04 | 313.8 | 0.0 |
| Orus-OCR-0.1-alpha (fast) | low_quality_photo_lines | line | raw | 10 | 0 | measured | 0.2876 | 0.5393 | 0.3115 | 0.7857 | 0.0 | 19.33 | 313.8 | 0.0 |
| Orus-OCR-0.1-alpha (fast) | ashrafulsohan_test_pages | page | safe_hybrid | 10 | 0 | measured | 0.1945 | 0.5721 | 0.2456 | 0.4848 | 0.0 | 256.83 | 390.5 | 0.0 |
| Orus-OCR-0.1-alpha (fast) | glyphscribe_unseen_fonts | line | raw | 10 | 0 | measured | 0.8118 | 1.0 | 0.8329 | 1.0333 | 0.0 | 7.52 | 386.5 | 0.0 |
| Orus-OCR-0.1-alpha (fast) | tagore_mixed_page | page | safe_hybrid | 1 | 0 | measured | 0.196 | 0.4651 | 0.1827 | 0.8889 | 0.0 | 256.12 | 364.7 | 0.0 |
| GraDeT-HTR | ALL | word/line | unavailable | 0 | 0 | blocked_requires_author_weights |  |  |  |  |  |  |  | 0 |
| OpenRouter Vision | rupom_budget_sample | line | raw | 0 | 0 | skipped_no_api_key |  |  |  |  |  |  |  | 0 |

## Key Engineering Findings

- **Selected Production Local Engine**: `Orus-OCR-0.1-alpha` is verified operational offline on CPU at low memory footprint and provides per-line confidence scores plus Bangla+English+mixed detection.
- **GraDeT-HTR**: Adapter and `BnGraphemizer` are integrated, while official pretrained recognition weights are gated behind manual author email approval (`mahmudulyeamim@gmail.com`).
- **Cloud Provider**: OpenRouter Vision is the only application cloud route. Live API measurements await a user-owned replacement key and explicit opt-in.