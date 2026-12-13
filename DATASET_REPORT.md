# Dataset Acquisition, Licensing & Split Report

All dataset sources were verified directly from upstream APIs/cards. Non-commercial datasets are flagged and isolated from commercial training mixes, and benchmark-only datasets are strictly excluded from training splits.

## Dataset Inventory

| Dataset | License | Commercial Use | Role | Local Samples | Status | Notes |
|---|---|---|---|---:|---|---|
| [BN-HTRd (Mendeley 743k6dm543/4)](https://data.mendeley.com/datasets/743k6dm543/4) | CC BY 4.0 | Yes | Training Eligible | 14113 | `full_local_imported` | Full local release indexed without copying: 14113 labeled lines, 148 writer-disjoint writers, validation passed; 1 mislabeled workbook quarantined and 3 annotations without source images excluded. |
| [BanglaWriting (Mendeley r43wkvdk4w/1)](https://data.mendeley.com/datasets/r43wkvdk4w/1) | CC BY-NC 3.0 | No (Restricted) | Training Eligible | 3007 | `downloaded` | Non-commercial CC BY-NC 3.0; extracted 3007 writer-disjoint line crops. |
| [GlyphScribe Synthetic Bengali HW](https://github.com/tahsinchoudhury/GlyphScribe) | MIT (verify individual TTF font licenses) | Yes | Training Eligible | 120 | `ready_local` | Font-disjoint train/val/test split across 37 Bengali handwriting fonts |
| [GraDeT-HTR sample_train](https://github.com/mahmudulyeamim/GraDeT-HTR) | MIT | Yes | Training Eligible | 10 | `ready_local` | 10 real labeled Bengali word crops for smoke training |
| [ashrafulsohan/bengali-handwritten-text](https://huggingface.co/datasets/ashrafulsohan/bengali-handwritten-text) | cc-by-nc-4.0 | No (Restricted) | Training Eligible | 477 | `downloaded` | Verified via Hugging Face Hub |
| [meharuhanzz/OCR-Bench1000-Bengali](https://huggingface.co/datasets/meharuhanzz/OCR-Bench1000-Bengali) | mit | Yes | Benchmark Only (Isolated) | 0 | `gated_requires_auth` | Gated dataset on Hugging Face; requires user login & terms acceptance. |
| [rupomkhondaker/Bangla_OCR_Hand_writing](https://huggingface.co/datasets/rupomkhondaker/Bangla_OCR_Hand_writing) | Unstated (Benchmark Only) | No (Restricted) | Benchmark Only (Isolated) | 221 | `downloaded` | Verified via Hugging Face Hub |
| [shaoncsecu/BN-HTRd_Splitted](https://huggingface.co/datasets/shaoncsecu/BN-HTRd_Splitted) | cc-by-4.0 | Yes | Training Eligible | 0 | `gated_requires_auth` | Gated dataset on Hugging Face; requires user login & terms acceptance. |

## Leakage Prevention & Deduplication Controls

- **Perceptual Deduplication**: Hugging Face datasets were deduplicated with `imagehash.phash` before saving PNG crops.
- **Writer/Page-Disjoint Splits**: BanglaWriting lines are split deterministically by MD5 hash of the page/writer ID (`15%` test, `10%` val, `75%` train) so no writer page appears in multiple splits.
- **BN-HTRd Full Import**: The local release is indexed through a directory junction and split by deterministic writer hash. Every emitted image path is validated and source annotation anomalies are quarantined.
- **Font-Disjoint Synthetic Splits**: GlyphScribe synthetic lines are split by MD5 hash of the font family name (`15%` test unseen fonts, `15%` val, `70%` train).
- **Benchmark Isolation**: `rupomkhondaker/Bangla_OCR_Hand_writing` (221 real handwritten lines) is strictly kept out of training manifests and reserved for held-out evaluation.
- **Unicode Normalization**: Original transcriptions (`original_text`) are preserved alongside NFC-normalized Bengali strings (`text_nfc`).

## Gated / Large Remote Datasets

- `shaoncsecu/BN-HTRd_Splitted` (`cc-by-4.0`) and `meharuhanzz/OCR-Bench1000-Bengali` (`mit`) are gated on Hugging Face (`gated=true`) and require user login + terms acceptance.
- `BN-HTRd` (`743k6dm543/4`, CC BY 4.0) is imported from the user-provided full local release. `BanglaWriting` (`r43wkvdk4w/1`, CC BY-NC 3.0) is also imported locally; remote metadata remains recorded for provenance.