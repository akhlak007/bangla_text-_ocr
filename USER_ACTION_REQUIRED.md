# User Actions Required (Unavoidable Manual Steps Only)

All automated workspace setup, dependency resolution, public model/dataset downloads, preprocessing, OCR inference, REST API, dashboard build, and test execution have been performed autonomously. The items below genuinely require human action (account authentication, license acceptance, API keys, or cloud GPU runtime authorization).

> **Note:** Core local OCR (`Orus-OCR-0.1-alpha` + `Indra det.onnx`), REST API, React dashboard, HITL correction studio, and CPU smoke training all work **independently right now without completing any of these steps**.

---

## 1. Optional Cloud Vision API Keys (`NVIDIA_API_KEY` & `GEMINI_API_KEY`)

- **Why manual:** Requires personal developer account authentication, terms acceptance, and API key generation without enabling paid billing.
- **Google Gemini Vision API:**
  1. Visit [Google AI Studio](https://aistudio.google.com/) and sign in with your Google account.
  2. Click **Get API key → Create API key** in a free-tier project (verify no billing card is attached).
  3. Copy `.env.example` to `.env` and set `GEMINI_API_KEY=<your-key>`.
  4. Review free-tier data usage terms and quotas at [Gemini Pricing Docs](https://ai.google.dev/gemini-api/docs/pricing). The adapter discovers image-capable models at runtime; as of 2026-12-11 the preferred free-tier model is `gemini-3.5-flash-lite`.
- **NVIDIA Nemotron 3.5 Parse:**
  1. Visit [NVIDIA Nemotron 3.5 Parse API Reference](https://build.nvidia.com/nvidia/nemotron-3.5-parse/apireference) and sign in with an NVIDIA Developer account.
  2. Generate an API key (`nvapi-...`).
  3. Set `NVIDIA_API_KEY=<your-key>` inside `.env`.
- **Expected output:** `/api-usage` and `/health` report `api_key_configured: true`, enabling optional user-consented cloud verification fallback.
- **Independent work status:** Local OCR, preprocessing, REST API, dashboard, and tests continue working 100% offline without keys.

---

## 2. Gated Hugging Face Models & Datasets

- **Why manual:** These repositories returned `401 Unauthorized` or `gated: true` via Hugging Face API and require user account login + license acceptance.
- **Repositories:**
  1. **Orus-OCR-V1.0 Weights** (`https://huggingface.co/orus-research/Orus-OCR-V1.0`) — returned `401 Unauthorized`; currently replaced cleanly by public `mhabrar/Orus-OCR-V0` weights. Once access is granted/published, authenticate with `HF_TOKEN` and re-run `python scripts/download_models.py`.
  2. **BN-HTRd Splitted** (`https://huggingface.co/datasets/shaoncsecu/BN-HTRd_Splitted`, CC BY 4.0) — gated dataset; accept terms in browser while signed into Hugging Face.
  3. **OCR-Bench1000-Bengali** (`https://huggingface.co/datasets/meharuhanzz/OCR-Bench1000-Bengali`, MIT) — gated benchmark dataset; accept terms in browser while signed into Hugging Face.
- **How to apply token:** Set `HF_TOKEN=<your_read_token>` in `.env` and re-run `.venv\Scripts\python.exe scripts\acquire_datasets.py`.
- **One-command retry:** After accepting both repository conditions, run `powershell -ExecutionPolicy Bypass -File scripts\setup_external_sources.ps1`.

---

## 3. GraDeT-HTR Official Pretrained Recognition Weights

- **Why manual:** Per `third_party/GraDeT-HTR/README.md`, pretrained recognition weights and full synthetic data are **not publicly hosted** and are distributed only after email review by the authors for academic/research use.
- **Action:**
  1. Email `mahmudulyeamim@gmail.com` with your name, institutional affiliation, intended research purpose, brief project description, and citation commitment.
  2. Once received, save the `.pth` checkpoint to `models/gradet/gradet_htr.pth`.
- **Expected output:** `GET /health` reports `gradet.weights_available: true` and enables secondary GraDeT-HTR comparison.

---

## 4. Mendeley Full Dataset Archives (`BN-HTRd` & `BanglaWriting`)

- **Why manual:** Direct Mendeley CDN downloads (`public-files/.../file_downloaded`) returned `403 Forbidden` for automated HTTP clients (anti-bot protection).
- **Websites:**
  - **BN-HTRd (CC BY 4.0):** `https://data.mendeley.com/datasets/743k6dm543/4`
  - **BanglaWriting (CC BY-NC 3.0):** `https://data.mendeley.com/datasets/r43wkvdk4w/1`
- **Instructions:** Download `BN-HTR_Dataset.zip` (2.49 GB) or `converted.zip` (126 MB) in your browser and place extracted archives under `datasets/raw/bnhtrd/` or `datasets/raw/banglawriting/`.

---

## 5. Full GPU Model Fine-Tuning (Cloud GPU Authorization)

- **Why manual:** Local hardware (`AMD Ryzen 5 5625U`, `AMD Radeon Graphics`, `7.34 GiB RAM`) has no NVIDIA CUDA GPU. Local CPU smoke tests work directly, while full multi-hour training requires cloud GPU runtime authorization.
- **Instructions:**
  1. Upload `notebooks/Train_Orus_Colab.ipynb` or `notebooks/Train_GraDeT_Colab.ipynb` to [Google Colab](https://colab.research.google.com/) (or `notebooks/Train_Kaggle.ipynb` to [Kaggle Notebooks](https://www.kaggle.com/code)).
  2. Select a free GPU runtime (`T4` / `P100`), authenticate Google Drive / Kaggle session if saving checkpoints, and click **Run All**.
  3. Copy the exported `.onnx` and `.pt` checkpoints into `models/finetuned/` and register/activate via `Model Management` in the web dashboard.
