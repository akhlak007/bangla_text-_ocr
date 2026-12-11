# Preprocessing Benchmark Report

Evaluated on 40 real Bengali handwritten line images using `Orus-OCR-0.1-alpha` (`mode='line'`).

| Preset | CER | WER | Grapheme ER | Conjunct ER | Mean Conf | Latency (ms) | Delta CER vs Raw |
|---|---|---|---|---|---|---|---|
| `raw` | 0.4544 | 0.7087 | 0.4810 | 0.8382 | 0.6276 | 21.75 | 0.0000 |
| `safe_hybrid` | 0.5312 | 0.7700 | 0.5543 | 0.9118 | 0.5742 | 17.97 | +0.0768 |
| `scan_enhance` | 0.5322 | 0.7700 | 0.5543 | 0.9118 | 0.5761 | 17.65 | +0.0778 |
| `photo_cleanup` | 0.5113 | 0.7575 | 0.5435 | 0.8971 | 0.5920 | 19.37 | +0.0569 |
| `aggressive_binary` | 0.4637 | 0.7546 | 0.5005 | 0.8824 | 0.5946 | 21.59 | +0.0093 |

## Recommendation

- **Best measured cropped-line preset:** `raw` with CER `0.4544` on this validation sample.
- Presets that increase CER relative to `raw` (typically aggressive thresholding or heavy CLAHE that damages fine Bengali matra/diacritic strokes) remain disabled by default.
- The public API therefore defaults to mode-aware `auto`: `raw` for cropped lines and `safe_hybrid` for complete pages that may need orientation/deskew handling.