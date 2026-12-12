# Adaptive Hybrid Bangla Handwriting Recognition

A local-first Bengali handwriting recognition system for line images and full pages. It includes CPU inference, optional cloud verification, Bengali-aware evaluation, human corrections, fine-tuning utilities, a FastAPI service, and a React dashboard.

The default path is private and offline. Cloud providers are never required for local OCR and are used only when explicitly enabled.

## Windows quick start

Requirements: Windows 11, Python 3.10–3.12, Git, and Node.js 20 or newer.

```powershell
git clone <your-repository-url> adaptive-bangla-htr
cd adaptive-bangla-htr
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
scripts\start_windows.bat
```

Open `http://127.0.0.1:8000` for the dashboard or `http://127.0.0.1:8000/docs` for the API.

The setup script creates `.venv`, keeps caches inside the project drive, installs CPU dependencies, downloads public Orus/Indra assets, and creates `.env` from `.env.example`.

## Python package

For an existing environment:

```powershell
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

```python
from adaptive_bangla_htr import BanglaHTR

ocr = BanglaHTR()  # offline_mode=True and allow_cloud=False by default
result = ocr.recognize("handwritten-page.jpg", mode="page")
print(result["final_text_verbatim"])
```

The installed package also provides an offline command:

```powershell
bangla-htr handwritten-page.jpg --mode page --json
```

The `source` may be a filesystem path, encoded image bytes, or an OpenCV-style NumPy array. Use `mode="line"` for an already cropped text line. The default `auto` preprocessing uses the measured `raw` preset for line crops and `safe_hybrid` for full pages.

To allow cloud fallback, construct `RecognitionConfig(offline_mode=False, allow_cloud=True)` and supply the relevant key. Sensitive inputs remain protected by the per-call consent controls.

## Configuration and optional services

Runtime defaults are documented in `configs/default.yaml`. Copy `.env.example` to `.env` and edit only the settings you need.

- `GEMINI_API_KEY`: optional Gemini image-capable model discovery and recognition.
- `NVIDIA_API_KEY`: optional NVIDIA Nemotron Parse recognition.
- `OCR_ADMIN_TOKEN`: required for feedback review/images, model activation, and training start/cancel endpoints.
- `CORS_ALLOW_ORIGINS`: comma-separated trusted dashboard origins; defaults to local development origins.
- `HF_TOKEN`: optional access to datasets or models whose owners require authentication.

Do not commit `.env`. Cloud requests can incur provider-side data handling and quota implications; the dashboard and Python API keep cloud use disabled unless explicitly allowed.

### External source setup

Orus V0, Git Xet, Hugging Face datasets, and the NVIDIA configuration can be prepared together with:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_external_sources.ps1
```

For the gated `shaoncsecu/BN-HTRd_Splitted` and `meharuhanzz/OCR-Bench1000-Bengali` repositories, first accept their access conditions on Hugging Face, then put a read-only `HF_TOKEN` in `.env` and rerun the command. To test the public NVIDIA sample after setting `NVIDIA_API_KEY`:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_nvidia.py --live
```

## Verification commands

```powershell
.\.venv\Scripts\python.exe -m pytest -q
cd frontend
npm ci
npm run build
cd ..
.\.venv\Scripts\python.exe scripts\run_benchmarks.py --max-per-set 10
.\.venv\Scripts\python.exe scripts\calibrate_confidence.py --max-samples 20
.\.venv\Scripts\python.exe scripts\benchmark_preprocessing.py --max-samples 40
```

To reproduce the full evidence pass—including tests, builds, benchmarks, calibration, and both CPU smoke trainers—run:

```powershell
.\.venv\Scripts\python.exe scripts\verify_release.py --full --benchmark-samples 10
```

Benchmark results are written under `reports/`. Scores are produced only from labeled, locally available samples. Missing API keys or official GraDeT weights are recorded as skipped/blocked, never as fabricated measurements.

## Training

Local CPU smoke checks:

```powershell
.\.venv\Scripts\python.exe training\train_orus_smoke.py --steps 2 --summary-out reports\orus_smoke_summary.json
.\.venv\Scripts\python.exe training\train_gradet_smoke.py --steps 2 --summary-out reports\gradet_smoke_summary.json
```

Full fine-tuning is intended for a GPU. Generated Colab and Kaggle notebooks are in `notebooks/`. Only reviewed corrections with explicit consent and `training_eligible=true` may enter the correction-based training set.

Public feedback submission accepts only the SHA-256 identifier of an image already uploaded to the server. Review status, consent, eligibility, feedback listings, and stored images are server-controlled and require the admin token.

## Project map

- `adaptive_bangla_htr/`: stable reusable Python interface.
- `engines/`: Orus, GraDeT, Gemini, NVIDIA, and hybrid routing.
- `preprocessing/`: EXIF, resize, deskew, quality checks, enhancement, and segmentation.
- `verification/`: Bengali normalization, alignment, uncertainty, CER/WER/GER/conjunct metrics.
- `backend/`: FastAPI service, SQLite persistence, and remote/local client.
- `frontend/`: React/TypeScript dashboard.
- `training/`: Orus fine-tuning and CPU smoke trainers.
- `scripts/`: acquisition, model download, benchmark, calibration, and evaluation commands.
- `reports/`: generated evidence and technical audit.

## Known external blockers

Official GraDeT recognition weights require author approval. Some Hugging Face/Mendeley datasets require authentication, terms acceptance, or a browser download. Live cloud evaluation requires user-owned API keys. Full training requires authorization for a suitable GPU runtime. See `USER_ACTION_REQUIRED.md` for exact steps.

## Licenses

This repository combines components and datasets with different terms, including non-commercial restrictions. Review `LICENSE_NOTICES.md` before redistribution, commercial use, or training a deployable model. Model and dataset licenses override any general source-code permission.
