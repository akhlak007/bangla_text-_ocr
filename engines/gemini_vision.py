"""Google Gemini Vision API adapter using the official google-genai SDK."""
from __future__ import annotations

import os
import time
from typing import Any

from engines.base import BaseOCREngine, LinePrediction, OCRResult
from engines.cloud_utils import (
    CloudPolicyError,
    CloudRateLimitError,
    CloudUsageStore,
    encode_png_bytes,
    retry_with_backoff,
)
from verification.bengali_text import detect_script, format_ocr_outputs

OCR_SYSTEM_PROMPT = (
    "Transcribe ALL visible handwritten and printed text in this image verbatim. "
    "Preserve Bengali (Bangla) characters, conjuncts, vowel signs, danda (।), English words, "
    "and Bengali or Latin numerals exactly as written. Maintain original line breaks. "
    "Do NOT translate, summarize, paraphrase, or invent missing words. "
    "If a word or character is genuinely illegible, output [UNREADABLE] in its place. "
    "Return ONLY the transcribed text."
)

DEFAULT_PREFERRED_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.6-flash",
]


def _is_transient_gemini_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "resource_exhausted", "timeout", "503", "500", "unavailable"))


class GeminiVisionEngine(BaseOCREngine):
    """Adapter for Google Gemini Vision via google-genai SDK with dynamic model discovery."""

    name = "gemini_vision"

    def __init__(
        self,
        api_key: str | None = None,
        model_id: str | None = None,
        preferred_models: list[str] | None = None,
        max_rpm: int | None = None,
        max_rpd: int | None = None,
        timeout_sec: float | None = None,
        max_retries: int = 2,
        usage_store: CloudUsageStore | None = None,
        client_factory: Any = None,
    ):
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        env_model = os.environ.get("GEMINI_MODEL", "").strip()
        self.configured_model = model_id or env_model or None
        env_fallbacks = [m.strip() for m in os.environ.get("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()]
        self.preferred_models = preferred_models or env_fallbacks or list(DEFAULT_PREFERRED_MODELS)
        self.max_rpm = max_rpm or int(os.environ.get("GEMINI_MAX_RPM", "10"))
        self.max_rpd = max_rpd or int(os.environ.get("GEMINI_MAX_RPD", "150"))
        self.timeout_sec = timeout_sec or float(os.environ.get("GEMINI_TIMEOUT_SEC", "45"))
        self.max_retries = max_retries
        self.usage_store = usage_store or CloudUsageStore()
        self._client_factory = client_factory
        self._discovered_models: list[str] | None = None

    def _get_client(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory(self.api_key)
        from google import genai  # type: ignore

        return genai.Client(api_key=self.api_key.strip())

    def discover_available_models(self, refresh: bool = False) -> list[str]:
        """Query Gemini API models.list() and return vision/generateContent-capable model IDs."""
        if self._discovered_models is not None and not refresh:
            return self._discovered_models
        if not self.api_key or not self.api_key.strip():
            return []
        client = self._get_client()
        found: list[str] = []
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            short = name.replace("models/", "")
            actions = getattr(m, "supported_actions", None) or []
            if (not actions or "generateContent" in actions) and "gemini" in short.lower():
                if "embedding" not in short.lower() and "imagen" not in short.lower():
                    found.append(short)
        self._discovered_models = found
        return found

    def resolve_model_id(self) -> str:
        """Select configured model or best available free-tier vision Flash model."""
        if self.configured_model:
            return self.configured_model
        available = self.discover_available_models()
        if available:
            for candidate in self.preferred_models:
                if candidate in available:
                    return candidate
            flash_candidates = [m for m in available if "flash" in m.lower()]
            if flash_candidates:
                return flash_candidates[0]
            return available[0]
        return self.preferred_models[0]

    def health_check(self) -> dict[str, Any]:
        key_present = bool(self.api_key and self.api_key.strip())
        ok_rate, rate_msg = self.usage_store.check_rate_limits(self.name, self.max_rpm, self.max_rpd)
        return {
            "engine": self.name,
            "configured_model": self.configured_model or self.preferred_models[0],
            "discovered_models": self._discovered_models or [],
            "api_key_configured": key_present,
            "rate_limit_ok": ok_rate,
            "rate_limit_message": rate_msg,
            "max_rpm": self.max_rpm,
            "max_rpd": self.max_rpd,
        }

    def recognize(
        self,
        image_bgr: Any,
        *,
        allow_cloud: bool = False,
        is_sensitive: bool = True,
        offline_mode: bool = False,
        **kwargs: Any,
    ) -> OCRResult:
        if offline_mode:
            raise CloudPolicyError("Offline mode is active; Gemini cloud call blocked.")
        if is_sensitive and not allow_cloud:
            raise CloudPolicyError(
                "Cloud processing disabled by default for sensitive documents; explicit permission required."
            )
        if not allow_cloud:
            raise CloudPolicyError("Explicit cloud authorization (allow_cloud=True) is required.")
        if not self.api_key or not self.api_key.strip():
            raise CloudPolicyError("GEMINI_API_KEY is not configured.")

        model_id = self.resolve_model_id()
        png_bytes = encode_png_bytes(image_bgr)
        img_sha = self.usage_store.hash_image(png_bytes)
        cache_key = self.usage_store.make_cache_key(self.name, model_id, img_sha)
        cached_payload = self.usage_store.get_cached(cache_key)
        if cached_payload is not None:
            self.usage_store.record_usage(self.name, model_id, status="ok", cached=True)
            return self._build_result(
                cached_payload.get("text", ""),
                model_id=model_id,
                latency_ms=0.0,
                cached=True,
            )

        allowed, reason = self.usage_store.check_rate_limits(self.name, self.max_rpm, self.max_rpd)
        if not allowed:
            self.usage_store.record_usage(
                self.name, model_id, status="rate_limited", http_status=429, error_code="local_rate_limit"
            )
            raise CloudRateLimitError(reason or "Gemini rate limit exceeded")

        t0 = time.perf_counter()

        def _call() -> str:
            from google.genai import types  # type: ignore

            client = self._get_client()
            resp = client.models.generate_content(
                model=model_id,
                contents=[
                    types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                    OCR_SYSTEM_PROMPT,
                ],
                config=types.GenerateContentConfig(temperature=0.0),
            )
            return (getattr(resp, "text", None) or "").strip()

        try:
            text = retry_with_backoff(
                _call,
                max_retries=self.max_retries,
                base_delay=1.0,
                should_retry=_is_transient_gemini_error,
            )
        except Exception as exc:
            latency = round(1000.0 * (time.perf_counter() - t0), 2)
            self.usage_store.record_usage(
                self.name,
                model_id,
                status="error",
                http_status=429 if "429" in str(exc) else None,
                latency_ms=latency,
                error_code=type(exc).__name__,
            )
            raise

        latency = round(1000.0 * (time.perf_counter() - t0), 2)
        self.usage_store.put_cached(cache_key, self.name, model_id, img_sha, {"text": text})
        self.usage_store.record_usage(self.name, model_id, status="ok", http_status=200, latency_ms=latency)
        return self._build_result(text, model_id=model_id, latency_ms=latency, cached=False)

    def _build_result(self, raw_text: str, model_id: str, latency_ms: float, cached: bool) -> OCRResult:
        formatted = format_ocr_outputs(raw_text)
        lines = [
            LinePrediction(
                bbox=[0.0, 0.0, 0.0, 0.0],
                text=ln.strip(),
                conf=None,
                confidence_calibrated=False,
                lang=detect_script(ln),
            )
            for ln in formatted["verbatim"].splitlines()
            if ln.strip()
        ]
        return OCRResult(
            engine=self.name,
            model_version=model_id,
            language=detect_script(formatted["verbatim"]),
            text_verbatim=formatted["verbatim"],
            text_normalized=formatted["normalized"],
            lines=lines,
            mean_confidence=None,
            confidence_calibrated=False,
            latency_ms={"total": latency_ms},
            cached=cached,
            provenance={"provider": "google_gemini", "cached": cached},
        )
