"""Shared OCR engine interfaces and response schemas."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class LinePrediction:
    bbox: list[float]
    text: str
    conf: float | None
    confidence_calibrated: bool
    lang: str = "unknown"
    uncertain: bool = False
    unreadable: bool = False
    uncertainty_reasons: list[str] = field(default_factory=list)
    display_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["display_text"] is None:
            d["display_text"] = self.text
        return d


@dataclass
class OCRResult:
    engine: str
    model_version: str
    language: str
    text_verbatim: str
    text_normalized: str
    lines: list[LinePrediction] = field(default_factory=list)
    handwritten: str | None = None
    handwritten_score: float | None = None
    mean_confidence: float | None = None
    confidence_calibrated: bool = False
    latency_ms: dict[str, float] = field(default_factory=dict)
    memory_mb: float | None = None
    warnings: list[str] = field(default_factory=list)
    cached: bool = False
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "model_version": self.model_version,
            "language": self.language,
            "text_verbatim": self.text_verbatim,
            "text_normalized": self.text_normalized,
            "lines": [line.to_dict() for line in self.lines],
            "handwritten": self.handwritten,
            "handwritten_score": self.handwritten_score,
            "mean_confidence": self.mean_confidence,
            "confidence_calibrated": self.confidence_calibrated,
            "latency_ms": self.latency_ms,
            "memory_mb": self.memory_mb,
            "warnings": self.warnings,
            "cached": self.cached,
            "provenance": self.provenance,
        }


class BaseOCREngine:
    name: str = "base"

    def health_check(self) -> dict[str, Any]:
        raise NotImplementedError

    def recognize(self, image_bgr: Any, **kwargs: Any) -> OCRResult:
        raise NotImplementedError
