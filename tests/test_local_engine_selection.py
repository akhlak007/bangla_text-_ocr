"""Selectable local primary-engine routing contracts."""
from __future__ import annotations

import json
import numpy as np
import pytest

from adaptive_bangla_htr import BanglaHTR, RecognitionConfig
from engines.base import LinePrediction, OCRResult
from engines.hybrid_router import HybridOCRPipeline, HybridRoutingConfig
from engines.bengali_word_ocr_engine import (
    BengaliWordOCREngine,
    BengaliWordOCRReadinessError,
)


class _TrackingEngine:
    def __init__(self, name: str, text: str):
        self.name = name
        self.text = text
        self.calls = 0

    def health_check(self):
        return {"engine": self.name, "offline_ready": True}

    def recognize(self, image_bgr, mode="page", **kwargs):
        self.calls += 1
        return OCRResult(
            engine=self.name,
            model_version=f"{self.name}-test",
            language="bn",
            text_verbatim=self.text,
            text_normalized=self.text,
            lines=[LinePrediction([0, 0, 40, 20], self.text, 0.9, False, "bn")],
            handwritten="Yes",
            mean_confidence=0.9,
            latency_ms={"total": 1.0},
        )


def _image() -> np.ndarray:
    image = np.full((50, 150, 3), 255, dtype=np.uint8)
    image[15:35, 20:130] = 0
    return image


def _pipeline():
    orus = _TrackingEngine("orus", "ওরাস")
    bengali = _TrackingEngine("bengali_word_ocr", "বাংলা মডেল")
    pipeline = HybridOCRPipeline(
        orus_engine=orus,
        bengali_word_engine=bengali,
        routing_config=HybridRoutingConfig(offline_mode=True),
    )
    return pipeline, orus, bengali


def test_pipeline_selects_local_primary_without_running_the_other_engine():
    pipeline, orus, bengali = _pipeline()

    default_result = pipeline.process_image(_image(), mode="line")
    assert default_result["chosen_source"] == "local:orus"
    assert default_result["provenance"]["local_primary"]["engine"] == "orus"
    assert (orus.calls, bengali.calls) == (1, 0)

    selected = pipeline.process_image(
        _image(), mode="line", local_engine="bengali_word_ocr"
    )
    assert selected["chosen_source"] == "local:bengali_word_ocr"
    assert selected["final_text_verbatim"] == "বাংলা মডেল"
    assert selected["provenance"]["local_primary"]["engine"] == "bengali_word_ocr"
    assert (orus.calls, bengali.calls) == (1, 1)


def test_pipeline_rejects_unknown_local_engine_before_inference():
    pipeline, orus, bengali = _pipeline()
    with pytest.raises(ValueError, match="Unsupported local_engine"):
        pipeline.process_image(_image(), local_engine="unknown")
    assert (orus.calls, bengali.calls) == (0, 0)


def test_public_interface_supports_config_default_and_per_call_override():
    pipeline, orus, bengali = _pipeline()
    recognizer = BanglaHTR(
        config=RecognitionConfig(local_engine="bengali_word_ocr"), pipeline=pipeline
    )

    configured = recognizer.recognize(_image(), mode="line")
    overridden = recognizer.recognize(_image(), mode="line", local_engine="orus")
    assert configured["chosen_source"] == "local:bengali_word_ocr"
    assert overridden["chosen_source"] == "local:orus"
    assert (orus.calls, bengali.calls) == (1, 1)

    health = recognizer.health_check()
    assert health["local_engine"] == "bengali_word_ocr"
    assert health["bengali_word_ocr"]["offline_ready"] is True


def test_public_config_rejects_unknown_local_engine():
    with pytest.raises(ValueError, match="local_engine"):
        RecognitionConfig(local_engine="unknown")


@pytest.mark.parametrize(
    "payload",
    [
        {"charset": ["ক", "ক"], "size": 2, "blank_index": 2},
        {"charset": ["ক্ষ"], "size": 1, "blank_index": 1},
        {"charset": ["ক"], "size": 2, "blank_index": 1},
        {"charset": ["ক"], "size": 1, "blank_index": 2},
    ],
)
def test_bengali_word_engine_rejects_semantically_invalid_vocab(tmp_path, payload):
    vocab = tmp_path / "charset.json"
    vocab.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    engine = BengaliWordOCREngine(weights_dir=tmp_path / "model", vocab_path=vocab)

    assert engine.health_check()["vocab_valid"] is False
    with pytest.raises(BengaliWordOCRReadinessError, match="vocabulary is missing or invalid"):
        engine.load()


def test_bengali_word_engine_reports_missing_saved_model_as_readiness_error(tmp_path):
    engine = BengaliWordOCREngine(weights_dir=tmp_path / "missing-model")
    with pytest.raises(BengaliWordOCRReadinessError, match="SavedModel not found"):
        engine.load()


@pytest.mark.local_model
def test_installed_bengali_word_saved_model_runs_offline():
    engine = BengaliWordOCREngine(threads=1)
    health = engine.health_check()
    if not health["offline_ready"]:
        pytest.skip("Optional Bengali Word OCR SavedModel runtime is not installed")
    result = engine.recognize(_image(), mode="word")
    assert result.engine == "bengali_word_ocr"
    assert result.model_version.startswith("bengali_word_ocr")
    assert engine.health_check()["loaded"] is True
