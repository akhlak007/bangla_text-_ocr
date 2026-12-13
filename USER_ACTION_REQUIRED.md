# User Actions Required (Unavoidable Manual Steps Only)

All automated workspace setup, dependency resolution, public model/dataset downloads, preprocessing, OCR inference, REST API, dashboard build, and test execution have been performed autonomously. The items below genuinely require human action (account authentication, license acceptance, API keys, or cloud GPU runtime authorization).

> **Note:** Core local OCR (`Orus-OCR-0.1-alpha` + `Indra det.onnx`), REST API, React dashboard, HITL correction studio, and CPU smoke training all work **independently right now without completing any of these steps**.

---

## 1. Optional OpenRouter Vision API Key

- **OpenRouter:** Revoke any key exposed in chat or logs. Create a replacement at `https://openrouter.ai/settings/keys`, store it only as `OPENROUTER_API_KEY` in `.env`, and use the dashboard's explicit cloud permission. The adapter enforces ZDR and denies provider data collection per request.

- **Why manual:** Requires personal developer account authentication, key revocation, and replacement key generation. Gemini and NVIDIA are disabled by application policy and require no keys.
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

## 4. Mendeley Full Dataset Archives (`BN-HTRd` & `BanglaWriting`) — Completed

- **Status:** The supplied local archives are configured. BN-HTRd is linked without copying and indexed into 14,113 validated labeled lines; BanglaWriting contains 3,007 imported lines.
- **Websites:**
  - **BN-HTRd (CC BY 4.0):** `https://data.mendeley.com/datasets/743k6dm543/4`
  - **BanglaWriting (CC BY-NC 3.0):** `https://data.mendeley.com/datasets/r43wkvdk4w/1`
- **No further action is required.** Keep the source folders in their current locations so the dataset junction remains valid.

---

## 5. Full GPU Model Fine-Tuning (Cloud GPU Authorization)

- **Why manual:** Local hardware (`AMD Ryzen 5 5625U`, `AMD Radeon Graphics`, `7.34 GiB RAM`) has no NVIDIA CUDA GPU. Local CPU smoke tests work directly, while full multi-hour training requires cloud GPU runtime authorization.
- **Instructions:**
  1. Upload `notebooks/Train_Orus_Colab.ipynb` or `notebooks/Train_GraDeT_Colab.ipynb` to [Google Colab](https://colab.research.google.com/) (or `notebooks/Train_Kaggle.ipynb` to [Kaggle Notebooks](https://www.kaggle.com/code)).
  2. Select a free GPU runtime (`T4` / `P100`), authenticate Google Drive / Kaggle session if saving checkpoints, and click **Run All**.
  3. Copy the exported `.onnx` and `.pt` checkpoints into `models/finetuned/` and register/activate via `Model Management` in the web dashboard.
