# Confidence Calibration Report

Evaluated on 40 validation samples (`ashrafulsohan` validation split + `GlyphScribe` val split).

- **Recommended `conf_low`**: `0.75`
- **Recommended `conf_high`**: `0.9`

| Threshold | Local Accepted % | Accepted Mean CER | Flagged Mean CER |
|---:|---:|---:|---:|
| 0.55 | 100.0% | 0.1655 | None |
| 0.65 | 100.0% | 0.1655 | None |
| 0.75 | 87.5% | 0.1598 | 0.2057 |
| 0.80 | 72.5% | 0.152 | 0.201 |
| 0.85 | 47.5% | 0.1236 | 0.2034 |
| 0.90 | 22.5% | 0.0949 | 0.186 |