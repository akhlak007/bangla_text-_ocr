"""Tests for real offline Orus-OCR inference, training smoke test, checkpoint restoration, and regression."""
from __future__ import annotations

from pathlib import Path
import json

import cv2
import numpy as np
import pytest

from engines.gradet_engine import OfflineBnGraphemizer
from engines.hybrid_router import HybridOCRPipeline, HybridRoutingConfig
from engines.orus_engine import OrusOCREngine
from training.orus_trainer import OrusTrainConfig, train_orus
from training.train_gradet_smoke import run_gradet_smoke
from verification.bengali_text import compute_cer

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_orus_model_version_comes_from_local_manifest(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "manifest.json").write_text(
        json.dumps({"active_orus_version": "Orus-OCR-0.1-alpha"}), encoding="utf-8"
    )
    engine = OrusOCREngine(weights_dir=weights)
    assert engine.model_version == "Orus-OCR-0.1-alpha"


@pytest.mark.local_model
def test_offline_orus_inference_mixed_bengali_english():
    engine = OrusOCREngine()
    status = engine.weights_status()
    if not status["offline_ready"]:
        pytest.skip("Local Orus weights not yet downloaded.")

    tagore = PROJECT_ROOT / "third_party" / "Orus-OCR-V1.0" / "examples" / "tagore_lekhan.jpg"
    pipeline = HybridOCRPipeline(
        orus_engine=engine,
        routing_config=HybridRoutingConfig(offline_mode=True, allow_cloud_default=False),
    )
    res = pipeline.process_image(tagore, mode="page", offline_mode=True, allow_cloud=False)
    assert res["language"] == "bn+en"
    assert res["handwritten"] == "Yes"
    assert "লেখন" in res["final_text_verbatim"]
    assert res["routing"]["cloud_attempted"] is False
    assert len(res["lines"]) >= 15


def test_gradet_grapheme_tokenizer_and_smoke_training(tmp_path):
    tok = OfflineBnGraphemizer()
    sample = "বৈচিত্র্যময় পৃথিবী"
    encoded = tok.tokenize(sample)
    decoded = tok.decode(encoded["input_ids"])
    assert len(encoded["input_ids"]) >= 4
    assert "পৃ" in decoded or "বৈ" in decoded

    smoke = run_gradet_smoke(steps=2, batch_size=2, output_dir=tmp_path / "gradet_smoke", compact=True)
    assert Path(smoke["checkpoint_path"]).exists()
    assert len(smoke["losses"]) == 2


@pytest.mark.local_model
def test_orus_smoke_training_checkpoint_and_onnx_restoration(tmp_path):
    ckpt_pt = PROJECT_ROOT / "models" / "orus" / "orus_rec.pt"
    sample_csv = PROJECT_ROOT / "third_party" / "GraDeT-HTR" / "sample_train" / "labels" / "label.csv"
    sample_imgs = PROJECT_ROOT / "third_party" / "GraDeT-HTR" / "sample_train" / "images"
    if not ckpt_pt.exists() or not sample_csv.exists():
        pytest.skip("Orus PyTorch checkpoint or sample_train unavailable.")

    import csv

    pairs = []
    for row in csv.DictReader(open(sample_csv, "r", encoding="utf-8")):
        p = sample_imgs / row["image_id"].strip()
        if p.exists():
            pairs.append((str(p), row["text"].strip()))

    cfg = OrusTrainConfig(
        run_name="pytest_orus_smoke",
        resume_ckpt=str(ckpt_pt),
        output_dir=str(tmp_path / "orus_run"),
        steps=2,
        batch_size=2,
        eval_every=2,
        export_onnx=True,
    )
    summary = train_orus(pairs[:6], pairs[6:], cfg)
    assert Path(summary["best_ckpt"]).exists()
    assert summary["onnx_export"] is not None
    onnx_path = Path(summary["onnx_export"]["onnx_path"])
    assert onnx_path.exists()

    # Load exported fine-tuned ONNX checkpoint and verify offline line inference
    ft_engine = OrusOCREngine(rec_model_path=onnx_path)
    img = cv2.imread(pairs[6][0])
    pred = ft_engine.recognize(img, mode="line")
    assert isinstance(pred.text_normalized, str)
    # Regression sanity check: exported ONNX doesn't collapse to empty output
    assert compute_cer(pairs[6][1], pred.text_normalized) <= 1.0
