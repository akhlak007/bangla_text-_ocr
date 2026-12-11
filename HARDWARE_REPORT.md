# Hardware & Environment Inspection Report

Generated from live local machine telemetry during Phase 1 inspection.

## Host Hardware

| Component | Observed Value | Engineering Impact |
|---|---|---|
| Operating System | Windows 11 (`Windows-11-10.0.26300-SP0`, AMD64) | Windows PowerShell 5.1; avoid POSIX-only shell assumptions |
| CPU | AMD Ryzen 5 5625U with Radeon Graphics (12 logical processors, Family 25 Model 80 Stepping 0) | Good multi-core CPU inference throughput with ONNX Runtime (4–6 threads optimal) |
| GPU / VRAM | AMD Radeon (TM) Graphics (512 MiB UMA VRAM; no NVIDIA GPU, no CUDA toolkit, `nvidia-smi` not present) | Local CUDA training & `onnxruntime-gpu` are unsupported; run CPU ONNX Runtime / PyTorch CPU locally and offload full GPU training to Colab/Kaggle |
| System RAM | 7.34 GiB total (~0.73 GiB free at baseline inspection, 89% memory load) | Keep inference footprint minimal; avoid loading large (>100M param) transformers in production; use Orus-OCR-V1.0 (~12 MB total artifacts) |
| Disk `C:\` | 198.32 GiB total / **7.50 GiB free** | Do NOT place virtual environments, pip caches, or Hugging Face caches on `C:\` |
| Disk `D:\` | 138.75 GiB total / 126.68 GiB free | Houses `node.exe` (`v24.19.0`) and `npm.cmd` (`11.17.0`) |
| Disk `E:\` (Workspace) | 138.75 GiB total / **88.61 GiB free** | Place `.venv`, `.cache/huggingface`, `.cache/pip`, datasets, and checkpoints inside `E:\chat` |

## Toolchain Verification

- **Python**: `3.12.10` (`C:\Users\HP\AppData\Local\Programs\Python\Python312\python.exe`)
- **Virtual Environment**: `E:\chat\.venv` (isolated project environment)
- **Node.js / npm**: `v24.19.0` / `11.17.0` (`D:\node.exe`, `D:\npm.cmd`)
- **Git**: `2.55.0.windows.4` (`D:\Git\cmd\git.EXE`)
- **FFmpeg**: installed via WinGet (`ffmpeg.EXE`)
- **CUDA / NVIDIA Driver**: Not installed (no NVIDIA GPU hardware present)
- **Tesseract**: Not installed

## Architectural Decisions Driven by Hardware

1. **Primary Production Local Engine — active local Orus release (`onnxruntime` CPU)**:
   - The currently downloaded public fallback is Orus-OCR-0.1-alpha: 1.06M parameters, a 4.27 MB recognizer, and roughly 8.4 MB for the core pipeline artifacts. V1 can replace it when its official weights are accessible.
   - Designed explicitly for CPU inference; the local 10-sample benchmark measured roughly 14–404 ms depending on line/page mode and fast/shipped settings.
   - Supports Bangla, English, and mixed Bangla+English (`bn`, `en`, `bn+en`) with line-level confidence scores.
2. **Secondary Engine — GraDeT-HTR**:
   - Decoder-only Transformer (`DTrOCR` architecture with 12 GPT-2 layers, ~100M+ parameters) + `BnGraphemizer` grapheme tokenizer + YOLOv5 (`BN-DRISHTI`) segmentation.
   - Impractical for low-RAM CPU real-time serving and gated behind manual author approval for pretrained weights, so implemented as an optional secondary adapter, tokenizer/pipeline integration, local tiny smoke-test target, and Colab/Kaggle GPU training notebook.
3. **Storage & Cache Isolation**:
   - Startup scripts and configuration explicitly bind `HF_HOME`, `PIP_CACHE_DIR`, `TORCH_HOME`, `TMP`, and `TEMP` inside `E:\chat\.cache` and `E:\chat\.tmp` to protect `C:\` disk space.
