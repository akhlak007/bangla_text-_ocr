# Confidence Calibration Report

Evaluated on 40 stratified validation samples: 23 pages with `safe_hybrid` and 17 cropped lines with `raw`.

- **Recommended `conf_low`**: `0.7`
- **Recommended `conf_high`**: `0.85`

| Threshold | Local Accepted % | Accepted Mean CER | Flagged Mean CER |
|---:|---:|---:|---:|
| 0.55 | 57.5% | 0.1747 | 0.6082 |
| 0.65 | 57.5% | 0.1747 | 0.6082 |
| 0.75 | 50.0% | 0.1731 | 0.5448 |
| 0.80 | 40.0% | 0.1673 | 0.4868 |
| 0.85 | 27.5% | 0.1416 | 0.4414 |
| 0.90 | 5.0% | 0.0709 | 0.3741 |