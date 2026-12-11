"""Reusable Python OCR client supporting both direct in-process inference and REST API calls."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from engines.hybrid_router import HybridOCRPipeline, HybridRoutingConfig
from engines.orus_engine import OrusOCREngine
from preprocessing.pipeline import PreprocessConfig, Preprocessor


class BanglaHTRClient:
    """Drop-in Python client for future project integration (local or remote FastAPI)."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        offline_mode: bool = True,
        allow_cloud: bool = False,
        preset: str = "auto",
        weights_dir: str | Path | None = None,
        threads: int = 4,
        timeout_sec: float = 60.0,
    ):
        self.base_url = base_url.rstrip("/") if base_url else None
        self.timeout_sec = timeout_sec
        self.offline_mode = offline_mode
        self.allow_cloud = allow_cloud
        self.preset = preset

        if self.base_url is None:
            self._pipeline = HybridOCRPipeline(
                orus_engine=OrusOCREngine(weights_dir=weights_dir, threads=threads),
                preprocessor=Preprocessor(
                    PreprocessConfig.from_preset("safe_hybrid" if preset == "auto" else preset)
                ),
                routing_config=HybridRoutingConfig(
                    offline_mode=offline_mode,
                    allow_cloud_default=allow_cloud,
                ),
            )
        else:
            self._pipeline = None

    def recognize(
        self,
        image_path: str | Path,
        *,
        mode: str = "page",
        fast: bool = False,
        allow_cloud: bool | None = None,
        is_sensitive: bool = True,
    ) -> dict[str, Any]:
        if self._pipeline is not None:
            return self._pipeline.process_image(
                image_path,
                mode=mode,
                fast=fast,
                preset=self.preset,
                allow_cloud=self.allow_cloud if allow_cloud is None else allow_cloud,
                is_sensitive=is_sensitive,
                offline_mode=self.offline_mode,
            )
        p = Path(image_path)
        with open(p, "rb") as f, httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(
                f"{self.base_url}/ocr",
                files={"file": (p.name, f, "image/png")},
                data={
                    "mode": mode,
                    "fast": str(fast).lower(),
                    "preset": self.preset,
                    "allow_cloud": str(self.allow_cloud if allow_cloud is None else allow_cloud).lower(),
                    "is_sensitive": str(is_sensitive).lower(),
                },
            )
            resp.raise_for_status()
            return resp.json()

    def submit_feedback(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.base_url is None:
            raise RuntimeError("submit_feedback requires remote base_url or AppDatabase directly.")
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(f"{self.base_url}/feedback", json=payload)
            resp.raise_for_status()
            return resp.json()
