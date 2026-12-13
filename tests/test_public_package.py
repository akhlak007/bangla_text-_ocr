"""Public-package contract tests for reusable local and remote integration."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from adaptive_bangla_htr import BanglaHTR, RecognitionConfig, __version__
from adaptive_bangla_htr.cli import build_parser
from engines.base import LinePrediction, OCRResult
from engines.hybrid_router import HybridOCRPipeline, HybridRoutingConfig


class _StubEngine:
    name = "stub"

    def recognize(self, image_bgr, mode="page", fast=False):
        assert image_bgr.ndim == 3
        return OCRResult(
            engine="stub",
            model_version="test",
            language="bn",
            text_verbatim="বাংলা লেখা",
            text_normalized="বাংলা লেখা",
            lines=[LinePrediction([0, 0, 20, 10], "বাংলা লেখা", 0.95, True, "bn")],
            handwritten="Yes",
            handwritten_score=0.9,
            mean_confidence=0.95,
            confidence_calibrated=True,
        )


def _png_bytes() -> bytes:
    image = np.full((40, 120, 3), 255, dtype=np.uint8)
    cv2.putText(image, "test", (4, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    ok, data = cv2.imencode(".png", image)
    assert ok
    return data.tobytes()


def test_public_package_recognizes_bytes_offline_by_default(tmp_path: Path):
    pipeline = HybridOCRPipeline(
        orus_engine=_StubEngine(),  # type: ignore[arg-type]
        routing_config=HybridRoutingConfig(offline_mode=True, allow_cloud_default=False),
    )
    recognizer = BanglaHTR(pipeline=pipeline)
    result = recognizer.recognize(_png_bytes(), mode="line")

    assert __version__ == "1.0.0"
    assert result["final_text_verbatim"] == "বাংলা লেখা"
    assert result["routing"]["offline_mode"] is True
    assert result["routing"]["cloud_attempted"] is False
    assert result["preprocessing"]["preset"] == "raw"


def test_public_package_validates_modes_and_configuration():
    cfg = RecognitionConfig(offline_mode=True, allow_cloud=False, preset="auto")
    recognizer = BanglaHTR(config=cfg, pipeline=object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mode"):
        recognizer.recognize(_png_bytes(), mode="document")

    with pytest.raises(ValueError, match="cannot be enabled"):
        RecognitionConfig(offline_mode=True, allow_cloud=True)


def test_cli_contract_exposes_offline_recognition_options():
    parser = build_parser()
    args = parser.parse_args(
        [
            "sample.png",
            "--mode",
            "line",
            "--local-engine",
            "bengali_word_ocr",
            "--json",
        ]
    )

    assert args.image == Path("sample.png")
    assert args.mode == "line"
    assert args.json is True
    assert args.local_engine == "bengali_word_ocr"
