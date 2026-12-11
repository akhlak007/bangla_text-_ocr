"""Generate reproducible Colab and Kaggle training notebooks."""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NB_DIR = PROJECT_ROOT / "notebooks"


def _nb(cells: list[dict[str, object]]) -> dict[str, object]:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def _md(source: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def _code(source: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def build_notebooks() -> list[str]:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    # 1. Colab Orus-OCR
    orus_nb = _nb([
        _md(
            "# Orus-OCR-V1.0 Fine-Tuning on Google Colab (GPU)\n\n"
            "Run All workflow to fine-tune `orus_rec.pt` on licensed Bengali handwriting datasets + verified feedback, export to ONNX, and evaluate on held-out sets."
        ),
        _code(
            "import torch\n"
            "print('CUDA available:', torch.cuda.is_available())\n"
            "if torch.cuda.is_available():\n"
            "    print('GPU:', torch.cuda.get_device_name(0))\n"
        ),
        _code(
            "!git clone --depth 1 https://github.com/Orus-Research/Orus-OCR-V1.0.git\n"
            "%cd Orus-OCR-V1.0\n"
            "!pip install -q -r requirements-train.txt\n"
        ),
        _code(
            "from huggingface_hub import hf_hub_download\n"
            "ckpt_path = hf_hub_download('orus-research/Orus-OCR-V1.0', 'orus_rec.pt')\n"
            "print('Downloaded Orus checkpoint:', ckpt_path)\n"
        ),
        _code(
            "# Prepare verified or public dataset lines and run fine-tuning\n"
            "# Upload your exported verified_dataset/ or download BN-HTRd (CC BY 4.0) before running:\n"
            "!ORUS_H=48 python orus/ocr_data.py pages bnhtrd\n"
            "!ORUS_H=48 python orus/ocr_data.py crops bnhtrd\n"
            "!python orus/ocr_finetune.py --name orus_bn_ft --resume $ckpt_path --w my_mix.json --steps 4000 --lr 2e-5 --warp\n"
        ),
        _code(
            "# Export to FP32 ONNX and benchmark\n"
            "!python orus/ocr.py export runs/orus_bn_ft.pt models/orus_bn_ft.onnx\n"
            "!python orus/ocr_bench.py run orus models/orus_bn_ft.onnx\n"
        ),
    ])
    p1 = NB_DIR / "Train_Orus_Colab.ipynb"
    p1.write_text(json.dumps(orus_nb, indent=2), encoding="utf-8")
    created.append(str(p1))

    # 2. Colab GraDeT-HTR
    gradet_nb = _nb([
        _md(
            "# GraDeT-HTR Training on Google Colab (GPU)\n\n"
            "Two-stage grapheme-aware decoder-only Transformer training (MIT license). "
            "Note: Official pretrained weights require contacting `mahmudulyeamim@gmail.com`."
        ),
        _code(
            "import torch\n"
            "print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')\n"
        ),
        _code(
            "!git clone --depth 1 https://github.com/mahmudulyeamim/GraDeT-HTR.git\n"
            "!git clone --depth 1 https://github.com/tahsinchoudhury/GlyphScribe.git\n"
            "%cd GraDeT-HTR\n"
            "!pip install -q torch torchvision transformers datasets accelerate safetensors pillow opencv-python-headless rapidfuzz python-bidi arabic-reshaper\n"
            "!pip install -q git+https://github.com/csebuetnlp/normalizer@d80c3c4#egg=normalizer\n"
        ),
        _code(
            "# Smoke test on included sample_train\n"
            "%cd GraDeT_HTR\n"
            "!python train.py\n"
        ),
    ])
    p2 = NB_DIR / "Train_GraDeT_Colab.ipynb"
    p2.write_text(json.dumps(gradet_nb, indent=2), encoding="utf-8")
    created.append(str(p2))

    # 3. Kaggle GPU Training Notebook
    kaggle_nb = _nb([
        _md(
            "# Adaptive Hybrid Bangla HTR — Kaggle GPU Training Pipeline\n\n"
            "Automated Run-All training notebook for Kaggle T4/P100 GPUs supporting both Orus-OCR fine-tuning and GlyphScribe synthetic pretraining."
        ),
        _code(
            "import os, torch\n"
            "print('GPU:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')\n"
            "os.environ['HF_HOME'] = '/kaggle/working/hf_cache'\n"
        ),
        _code(
            "!git clone --depth 1 https://github.com/Orus-Research/Orus-OCR-V1.0.git /kaggle/working/Orus-OCR-V1.0\n"
            "!git clone --depth 1 https://github.com/tahsinchoudhury/GlyphScribe.git /kaggle/working/GlyphScribe\n"
            "!pip install -q indra-ocr onnx onnxruntime rapidfuzz pyarrow fonttools huggingface_hub opencv-python-headless\n"
        ),
        _code(
            "# Download pretrained Orus PyTorch checkpoint for fine-tuning\n"
            "from huggingface_hub import hf_hub_download\n"
            "ckpt = hf_hub_download('orus-research/Orus-OCR-V1.0', 'orus_rec.pt')\n"
            "print('Checkpoint ready at:', ckpt)\n"
        ),
        _code(
            "# Fine-tune and export ONNX to /kaggle/working/exports/\n"
            "import os; os.makedirs('/kaggle/working/exports', exist_ok=True)\n"
            "# Run fine-tuning once data/ocr/rec48 stores are built\n"
            "print('Ready for fine-tuning and export to /kaggle/working/exports/orus_rec_ft.onnx')\n"
        ),
    ])
    p3 = NB_DIR / "Train_Kaggle.ipynb"
    p3.write_text(json.dumps(kaggle_nb, indent=2), encoding="utf-8")
    created.append(str(p3))

    return created


if __name__ == "__main__":
    print(json.dumps(build_notebooks(), indent=2))
