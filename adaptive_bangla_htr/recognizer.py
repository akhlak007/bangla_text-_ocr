"""Stable in-process recognition interface built on the shared hybrid pipeline."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from engines.hybrid_router import (
    SUPPORTED_LOCAL_ENGINES,
    HybridOCRPipeline,
    HybridRoutingConfig,
)
from engines.bengali_word_ocr_engine import BengaliWordOCREngine
from engines.orus_engine import OrusOCREngine
from preprocessing.pipeline import PreprocessConfig, Preprocessor


@dataclass(frozen=True)
class RecognitionConfig:
    """Runtime defaults for reusable local recognition."""

    offline_mode: bool = True
    allow_cloud: bool = False
    is_sensitive: bool = True
    preset: str = "auto"
    weights_dir: str | Path | None = None
    threads: int = 4
    local_engine: str = "orus"

    def __post_init__(self) -> None:
        if self.offline_mode and self.allow_cloud:
            raise ValueError("allow_cloud cannot be enabled while offline_mode is True")
        if self.threads < 1:
            raise ValueError("threads must be at least 1")
        if self.preset != "auto":
            PreprocessConfig.from_preset(self.preset)
        if self.local_engine not in SUPPORTED_LOCAL_ENGINES:
            raise ValueError(
                f"local_engine must be one of: {', '.join(SUPPORTED_LOCAL_ENGINES)}"
            )


class BanglaHTR:
    """Recognize Bengali handwriting locally, with explicitly enabled cloud fallback."""

    def __init__(
        self,
        config: RecognitionConfig | None = None,
        *,
        pipeline: HybridOCRPipeline | None = None,
    ) -> None:
        self.config = config or RecognitionConfig()
        self.pipeline = pipeline or HybridOCRPipeline(
            orus_engine=OrusOCREngine(
                weights_dir=self.config.weights_dir,
                threads=self.config.threads,
            ),
            bengali_word_engine=BengaliWordOCREngine(
                weights_dir=os.environ.get("BENGALI_WORD_OCR_WEIGHTS_DIR") or None,
                vocab_path=os.environ.get("BENGALI_WORD_OCR_VOCAB_PATH") or None,
                threads=int(os.environ.get("BENGALI_WORD_OCR_THREADS", self.config.threads)),
            ),
            preprocessor=Preprocessor(PreprocessConfig.from_preset("safe_hybrid")),
            routing_config=HybridRoutingConfig(
                offline_mode=self.config.offline_mode,
                allow_cloud_default=self.config.allow_cloud,
            ),
        )

    def recognize(
        self,
        source: str | Path | bytes | np.ndarray,
        *,
        mode: str = "page",
        fast: bool = False,
        preset: str | None = None,
        allow_cloud: bool | None = None,
        is_sensitive: bool | None = None,
        force_cloud: bool = False,
        use_secondary_local: bool = False,
        cloud_provider: str | None = None,
        local_engine: str | None = None,
    ) -> dict[str, Any]:
        """Return structured OCR output for a line or complete page image."""
        if mode not in {"line", "page"}:
            raise ValueError("mode must be 'line' or 'page'")

        active_allow_cloud = self.config.allow_cloud if allow_cloud is None else allow_cloud
        if self.config.offline_mode and active_allow_cloud:
            raise ValueError("cloud recognition cannot be enabled while offline_mode is True")

        return self.pipeline.process_image(
            source,
            mode=mode,
            fast=fast,
            preset=preset or self.config.preset,
            allow_cloud=active_allow_cloud,
            is_sensitive=self.config.is_sensitive if is_sensitive is None else is_sensitive,
            offline_mode=self.config.offline_mode,
            force_cloud=force_cloud,
            use_secondary_local=use_secondary_local,
            cloud_provider=cloud_provider,
            local_engine=local_engine or self.config.local_engine,
        )

    def health_check(self) -> dict[str, Any]:
        """Report local engine readiness without performing recognition."""
        return {
            "offline_mode": self.config.offline_mode,
            "allow_cloud": self.config.allow_cloud,
            "preset": self.config.preset,
            "local_engine": self.config.local_engine,
            "orus": self.pipeline.orus.health_check(),
            "bengali_word_ocr": self.pipeline.bengali_word.health_check(),
            "gradet": self.pipeline.gradet.health_check(),
        }
