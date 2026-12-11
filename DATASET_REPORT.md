# Dataset Acquisition, Licensing & Split Report

All dataset sources were verified directly from upstream APIs/cards. Non-commercial datasets are flagged and isolated from commercial training mixes, and benchmark-only datasets are strictly excluded from training splits.

## Dataset Inventory

| Dataset | License | Commercial Use | Role | Local Samples | Status | Notes |
|---|---|---|---|---:|---|---|
| [BN-HTRd (Mendeley 743k6dm543/4)](https://data.mendeley.com/datasets/743k6dm543/4) | CC BY 4.0 | Yes | Training Eligible | 0 | `available_remote` | Sample_Small.zip downloaded (0 imgs); full BN-HTR_Dataset.zip is 2608 MB |
| [BanglaWriting (Mendeley r43wkvdk4w/1)](https://data.mendeley.com/datasets/r43wkvdk4w/1) | CC BY-NC 3.0 | No (Restricted) | Training Eligible | 0 | `available_remote` | Non-commercial license (CC BY-NC 3.0). Writer/page-disjoint line crops extracted. |
| [GlyphScribe Synthetic Bengali HW](https://github.com/tahsinchoudhury/GlyphScribe) | MIT (verify individual TTF font licenses) | Yes | Training Eligible | 120 | `ready_local` | Font-disjoint train/val/test split across 37 Bengali handwriting fonts |
| [GraDeT-HTR sample_train](https://github.com/mahmudulyeamim/GraDeT-HTR) | MIT | Yes | Training Eligible | 10 | `ready_local` | 10 real labeled Bengali word crops for smoke training |
| [ashrafulsohan/bengali-handwritten-text](https://huggingface.co/datasets/ashrafulsohan/bengali-handwritten-text) | cc-by-nc-4.0 | No (Restricted) | Training Eligible | 300 | `downloaded` | Verified via Hugging Face Hub |
| [meharuhanzz/OCR-Bench1000-Bengali](https://huggingface.co/datasets/meharuhanzz/OCR-Bench1000-Bengali) | mit | Yes | Benchmark Only (Isolated) | 0 | `gated_requires_auth` | Gated dataset on Hugging Face; requires user login & terms acceptance. |
| [rupomkhondaker/Bangla_OCR_Hand_writing](https://huggingface.co/datasets/rupomkhondaker/Bangla_OCR_Hand_writing) | Unstated (Benchmark Only) | No (Restricted) | Benchmark Only (Isolated) | 221 | `downloaded` | Verified via Hugging Face Hub |
| [shaoncsecu/BN-HTRd_Splitted](https://huggingface.co/datasets/shaoncsecu/BN-HTRd_Splitted) | cc-by-4.0 | Yes | Training Eligible | 0 | `gated_requires_auth` | Gated dataset on Hugging Face; requires user login & terms acceptance. |

## Leakage Prevention & Deduplication Controls

- **Perceptual Deduplication**: Hugging Face datasets were deduplicated with `imagehash.phash` before saving PNG crops.
- **Writer/Page-Disjoint Splits**: BanglaWriting lines are split deterministically by MD5 hash of the page/writer ID (`15%` test, `10%` val, `75%` train) so no writer page appears in multiple splits.
- **Font-Disjoint Synthetic Splits**: GlyphScribe synthetic lines are split by MD5 hash of the font family name (`15%` test unseen fonts, `15%` val, `70%` train).
- **Benchmark Isolation**: `rupomkhondaker/Bangla_OCR_Hand_writing` (221 real handwritten lines) is strictly kept out of training manifests and reserved for held-out evaluation.
- **Unicode Normalization**: Original transcriptions (`original_text`) are preserved alongside NFC-normalized Bengali strings (`text_nfc`).

## Gated / Large Remote Datasets

- `shaoncsecu/BN-HTRd_Splitted` (`cc-by-4.0`) and `meharuhanzz/OCR-Bench1000-Bengali` (`mit`) are gated on Hugging Face (`gated=true`) and require user login + terms acceptance.
- `BN-HTRd` full archive (`BN-HTR_Dataset.zip`, 2.61 GB) is publicly listed on Mendeley (`CC BY 4.0`); `Sample_Small.zip` (76.1 MB) was downloaded locally for verification.