"""Adaptive hybrid OCR routing pipeline combining preprocessing, local OCR, and gated cloud fallback."""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from engines.base import OCRResult
from engines.bengali_word_ocr_engine import BengaliWordOCREngine
from engines.cloud_utils import CloudUsageStore, encode_png_bytes
from engines.gradet_engine import GraDeTHTREngine
from engines.openrouter_vision import OpenRouterVisionEngine
from engines.orus_engine import OrusOCREngine
from preprocessing.pipeline import PreprocessConfig, Preprocessor
from verification.bengali_text import (
    compute_cer,
    detect_script,
    format_ocr_outputs,
    highlight_uncertain_spans,
    is_garbled_or_unrecognized,
)

if TYPE_CHECKING:
    from engines.gemini_vision import GeminiVisionEngine
    from engines.nvidia_nemotron import NvidiaNemotronEngine

SUPPORTED_CLOUD_PROVIDERS = ("openrouter",)
SUPPORTED_LOCAL_ENGINES = ("orus", "bengali_word_ocr")


@dataclass
class HybridRoutingConfig:
    conf_high: float = 0.85
    conf_low: float = 0.70
    unreadable_conf_threshold: float = 0.40
    disagreement_cer_threshold: float = 0.25
    cloud_priority: list[str] = field(default_factory=lambda: ["openrouter"])
    offline_mode: bool = True
    allow_cloud_default: bool = False


class HybridOCRPipeline:
    """Orchestrates preprocessing -> local OCR -> confidence evaluation -> optional cloud verification."""

    def __init__(
        self,
        orus_engine: OrusOCREngine | None = None,
        bengali_word_engine: BengaliWordOCREngine | None = None,
        gradet_engine: GraDeTHTREngine | None = None,
        nvidia_engine: NvidiaNemotronEngine | None = None,
        gemini_engine: GeminiVisionEngine | None = None,
        openrouter_engine: OpenRouterVisionEngine | None = None,
        preprocessor: Preprocessor | None = None,
        routing_config: HybridRoutingConfig | None = None,
        usage_store: CloudUsageStore | None = None,
    ):
        self.usage_store = usage_store or CloudUsageStore()
        self.orus = orus_engine or OrusOCREngine()
        self.bengali_word = bengali_word_engine or BengaliWordOCREngine()
        self.gradet = gradet_engine or GraDeTHTREngine()
        # Retained only as optional compatibility handles for isolated adapter tests.
        # Application routing never constructs or invokes these providers.
        self.nvidia = nvidia_engine
        self.gemini = gemini_engine
        self.openrouter = openrouter_engine or OpenRouterVisionEngine(usage_store=self.usage_store)
        self.preprocessor = preprocessor or Preprocessor(PreprocessConfig.from_preset("safe_hybrid"))
        self.config = routing_config or HybridRoutingConfig()

    def _evaluate_triggers(
        self,
        local_result: OCRResult,
        quality: dict[str, Any],
        secondary_result: OCRResult | None = None,
        force_cloud: bool = False,
    ) -> list[str]:
        triggers: list[str] = []
        if force_cloud:
            triggers.append("explicit_verification_requested")

        mean_conf = local_result.mean_confidence
        if not local_result.text_verbatim.strip():
            triggers.append("empty_local_output")
        elif mean_conf is not None and mean_conf < self.config.conf_low:
            triggers.append(f"low_mean_confidence({mean_conf:.3f})")
        elif mean_conf is not None and mean_conf < self.config.conf_high:
            low_lines = sum(
                1 for ln in local_result.lines if ln.conf is not None and ln.conf < self.config.conf_high
            )
            if low_lines > 0:
                triggers.append(f"uncertain_lines({low_lines}/{len(local_result.lines)})")

        if quality.get("is_poor_quality") and (mean_conf is None or mean_conf < self.config.conf_high):
            triggers.append("poor_image_quality")

        if any(is_garbled_or_unrecognized(ln.text) for ln in local_result.lines):
            triggers.append("unrecognized_or_garbled_chars")

        if secondary_result and secondary_result.text_verbatim.strip() and local_result.text_verbatim.strip():
            cer_diff = compute_cer(local_result.text_verbatim, secondary_result.text_verbatim)
            if cer_diff > self.config.disagreement_cer_threshold:
                triggers.append(f"local_engine_disagreement(cer={cer_diff:.3f})")

        return triggers

    def process_image(
        self,
        source: str | Path | bytes | np.ndarray,
        *,
        mode: str = "page",
        fast: bool = False,
        preset: str | None = None,
        allow_cloud: bool | None = None,
        is_sensitive: bool = True,
        offline_mode: bool | None = None,
        force_cloud: bool = False,
        use_secondary_local: bool = False,
        cloud_provider: str | None = None,
        local_engine: str = "orus",
    ) -> dict[str, Any]:
        if local_engine not in SUPPORTED_LOCAL_ENGINES:
            raise ValueError(
                f"Unsupported local_engine '{local_engine}'. "
                f"Must be one of: {', '.join(SUPPORTED_LOCAL_ENGINES)}."
            )
        if cloud_provider and cloud_provider not in SUPPORTED_CLOUD_PROVIDERS:
            raise ValueError(
                f"Unsupported cloud_provider '{cloud_provider}'. "
                f"Must be one of: {', '.join(SUPPORTED_CLOUD_PROVIDERS)}."
            )

        t_start = time.perf_counter()
        active_offline = self.config.offline_mode if offline_mode is None else offline_mode
        cloud_allowed = self.config.allow_cloud_default if allow_cloud is None else allow_cloud

        active_preset = "raw" if (preset == "auto" and mode == "line") else (
            "safe_hybrid" if preset == "auto" else preset
        )
        preproc = (
            Preprocessor(PreprocessConfig.from_preset(active_preset))
            if active_preset
            else self.preprocessor
        )
        prep = preproc.process(source)
        image_sha256 = hashlib.sha256(encode_png_bytes(prep.original_bgr)).hexdigest()

        # 1. Selected primary local OCR (Orus remains the default)
        local_engines = {
            "orus": self.orus,
            "bengali_word_ocr": self.bengali_word,
        }
        primary_engine = local_engines[local_engine]
        local_result = primary_engine.recognize(prep.processed_bgr, mode=mode, fast=fast)

        # 2. Optional secondary local OCR (GraDeT-HTR, only if available & requested)
        secondary_result: OCRResult | None = None
        secondary_error: str | None = None
        if use_secondary_local:
            status = self.gradet.health_check()
            if status.get("weights_available"):
                try:
                    secondary_result = self.gradet.recognize(prep.processed_bgr)
                except Exception as exc:
                    secondary_error = str(exc)
            else:
                secondary_error = status.get("note", "GraDeT-HTR weights unavailable")

        # 3. Evaluate routing triggers
        triggers = self._evaluate_triggers(
            local_result, prep.quality, secondary_result=secondary_result, force_cloud=force_cloud
        )

        # 4. Optional cloud fallback
        cloud_results: dict[str, Any] = {}
        cloud_errors: dict[str, str] = {}
        cloud_attempted = False
        best_cloud_text: str | None = None
        best_cloud_provider: str | None = None

        should_try_cloud = bool(triggers) and (not active_offline) and cloud_allowed and (
            (not is_sensitive) or bool(allow_cloud)
        )
        if should_try_cloud:
            providers = [cloud_provider] if cloud_provider else list(self.config.cloud_priority)
            engines = {"openrouter": self.openrouter}
            for prov in providers:
                engine = engines.get(prov)
                if engine is None:
                    continue
                cloud_attempted = True
                try:
                    cres = engine.recognize(
                        prep.processed_bgr,
                        allow_cloud=True,
                        is_sensitive=is_sensitive,
                        offline_mode=active_offline,
                    )
                    cloud_results[prov] = cres.to_dict()
                    if cres.text_verbatim.strip() and best_cloud_text is None:
                        best_cloud_text = cres.text_verbatim
                        best_cloud_provider = prov
                        break
                except Exception as exc:
                    cloud_errors[prov] = f"{type(exc).__name__}: {str(exc)[:200]}"

        # 5. Uncertainty analysis & cross-output verification
        line_dicts = [ln.to_dict() for ln in local_result.lines]
        verification_summary = highlight_uncertain_spans(
            line_dicts,
            cloud_text=best_cloud_text,
            conf_threshold=self.config.conf_high,
            unreadable_threshold=self.config.unreadable_conf_threshold,
        )

        # Choose final transcription conservatively:
        # Cloud output is NOT ground truth; only replace local text if local failed/empty
        # or local confidence is below conf_low and cloud returned non-empty text.
        local_text = local_result.text_verbatim.strip()
        mean_conf = local_result.mean_confidence
        if (
            best_cloud_text
            and (
                force_cloud
                or not local_text
                or (mean_conf is not None and mean_conf < self.config.conf_low)
            )
        ):
            chosen_text = best_cloud_text
            chosen_source = f"cloud:{best_cloud_provider}"
        else:
            chosen_text = local_result.text_verbatim
            chosen_source = f"local:{local_result.engine}"

        formatted_final = format_ocr_outputs(chosen_text)
        total_ms = round(1000.0 * (time.perf_counter() - t_start), 2)

        return {
            "image_sha256": image_sha256,
            "mode": mode,
            "language": detect_script(formatted_final["verbatim"]),
            "handwritten": local_result.handwritten,
            "handwritten_score": local_result.handwritten_score,
            "final_text_verbatim": formatted_final["verbatim"],
            "final_text_normalized": formatted_final["normalized"],
            "chosen_source": chosen_source,
            "human_verified": False,
            "needs_review": verification_summary["needs_review"] or bool(triggers),
            "mean_confidence": local_result.mean_confidence,
            "confidence_calibrated": local_result.confidence_calibrated,
            "lines": verification_summary["lines"],
            "uncertain_spans": verification_summary["uncertain_spans"],
            "word_diffs": verification_summary["word_diffs"],
            "preprocessing": {
                "preset": preproc.config.preset,
                "applied_steps": prep.applied_steps,
                "skew_angle_deg": prep.skew_angle_deg,
                "perspective_corrected": prep.perspective_corrected,
                "quality": prep.quality,
                "text_regions": prep.text_regions,
                "segmented_lines": prep.segmented_lines,
                "original_shape": list(prep.original_bgr.shape[:2]),
                "processed_shape": list(prep.processed_bgr.shape[:2]),
            },
            "routing": {
                "offline_mode": active_offline,
                "cloud_allowed": cloud_allowed,
                "is_sensitive": is_sensitive,
                "triggers": triggers,
                "cloud_attempted": cloud_attempted,
                "cloud_used": best_cloud_provider,
                "cloud_errors": cloud_errors,
            },
            "provenance": {
                "local_primary": local_result.to_dict(),
                "local_secondary": secondary_result.to_dict() if secondary_result else None,
                "local_secondary_error": secondary_error,
                "cloud": cloud_results,
            },
            "latency_ms": {
                **local_result.latency_ms,
                "pipeline_total": total_ms,
            },
        }
