"""OpenRouter vision adapter for privacy-gated OCR verification."""
from __future__ import annotations

import base64
import hashlib
import os
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from engines.base import BaseOCREngine, LinePrediction, OCRResult
from engines.cloud_utils import (
    CloudPolicyError,
    CloudRateLimitError,
    CloudUsageStore,
    encode_png_bytes,
    make_attempt_recorder,
    retry_with_backoff,
)
from verification.bengali_text import detect_script, format_ocr_outputs

DEFAULT_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_OPENROUTER_MODEL = "google/gemini-3-flash-preview"
ALLOWED_OPENROUTER_HOSTS = {"openrouter.ai", "www.openrouter.ai"}

OCR_PROMPT = (
    "Transcribe all visible handwritten and printed text verbatim. Preserve Bengali characters, "
    "conjuncts, vowel signs, punctuation, English words, numerals, and original line breaks. "
    "Do not translate, summarize, or invent text. Use [UNREADABLE] only for genuinely illegible "
    "content. Return only the transcription."
)


class _TransientHTTPError(RuntimeError):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


class _EmptyResponseError(RuntimeError):
    """The provider returned HTTP 200 without usable transcription text."""


class _IncompleteResponseError(RuntimeError):
    """The provider truncated or filtered the completion."""


def _validate_endpoint(endpoint: str) -> str:
    """Reject non-HTTPS or off-host endpoints so the API key cannot be exfiltrated."""
    parsed = urlparse(endpoint)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host not in ALLOWED_OPENROUTER_HOSTS:
        raise ValueError(
            "OPENROUTER_URL must use HTTPS on openrouter.ai; refusing to send credentials elsewhere."
        )
    return endpoint


class OpenRouterVisionEngine(BaseOCREngine):
    """OpenAI-compatible image input through OpenRouter with strict provider privacy controls."""

    name = "openrouter"

    def __init__(
        self,
        api_key: str | None = None,
        model_id: str | None = None,
        endpoint: str | None = None,
        max_tokens: int | None = None,
        max_rpm: int | None = None,
        max_rpd: int | None = None,
        timeout_sec: float | None = None,
        max_retries: int = 2,
        usage_store: CloudUsageStore | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY", "")
        self.model_id = model_id or os.environ.get("OPENROUTER_MODEL") or DEFAULT_OPENROUTER_MODEL
        self.endpoint = _validate_endpoint(
            endpoint or os.environ.get("OPENROUTER_URL") or DEFAULT_OPENROUTER_URL
        )
        self.max_tokens = max_tokens or int(os.environ.get("OPENROUTER_MAX_TOKENS", "2048"))
        self.max_rpm = max_rpm or int(os.environ.get("OPENROUTER_MAX_RPM", "10"))
        self.max_rpd = max_rpd or int(os.environ.get("OPENROUTER_MAX_RPD", "100"))
        self.timeout_sec = timeout_sec or float(os.environ.get("OPENROUTER_TIMEOUT_SEC", "60"))
        self.max_retries = max_retries
        self.usage_store = usage_store or CloudUsageStore()
        self._transport = transport

    def health_check(self) -> dict[str, Any]:
        allowed, reason = self.usage_store.check_rate_limits(self.name, self.max_rpm, self.max_rpd)
        return {
            "engine": self.name,
            "model_id": self.model_id,
            "endpoint": self.endpoint,
            "api_key_configured": bool(self.api_key.strip()),
            "rate_limit_ok": allowed,
            "rate_limit_message": reason,
            "max_rpm": self.max_rpm,
            "max_rpd": self.max_rpd,
            "zero_data_retention_required": True,
            "provider_data_collection": "deny",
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
            raise CloudPolicyError("Offline mode is active; OpenRouter cloud call blocked.")
        if is_sensitive and not allow_cloud:
            raise CloudPolicyError(
                "Cloud processing disabled for sensitive documents; explicit permission required."
            )
        if not allow_cloud:
            raise CloudPolicyError("Explicit cloud authorization (allow_cloud=True) is required.")
        if not self.api_key.strip():
            raise CloudPolicyError("OPENROUTER_API_KEY is not configured.")

        png_bytes = encode_png_bytes(image_bgr)
        image_sha = self.usage_store.hash_image(png_bytes)
        config_fingerprint = hashlib.sha256(
            f"{self.max_tokens}:{OCR_PROMPT}".encode("utf-8")
        ).hexdigest()[:16]
        cache_key = self.usage_store.make_cache_key(
            self.name, f"{self.model_id}@{config_fingerprint}", image_sha
        )
        cached = self.usage_store.get_cached(cache_key)
        if cached is not None:
            self.usage_store.record_usage(self.name, self.model_id, status="ok", cached=True)
            return self._build_result(str(cached.get("text", "")), latency_ms=0.0, cached=True)

        data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
        request_payload = {
            "model": self.model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": OCR_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "provider": {"zdr": True, "data_collection": "deny"},
        }
        started = time.perf_counter()

        def _call() -> tuple[int, str]:
            client_kwargs: dict[str, Any] = {"timeout": self.timeout_sec}
            if self._transport is not None:
                client_kwargs["transport"] = self._transport
            with httpx.Client(**client_kwargs) as client:
                response = client.post(
                    self.endpoint,
                    headers={
                        "Authorization": f"Bearer {self.api_key.strip()}",
                        "Content-Type": "application/json",
                    },
                    json=request_payload,
                )
            if response.status_code in (429, 500, 502, 503, 504):
                raise _TransientHTTPError(response.status_code, f"OpenRouter HTTP {response.status_code}")
            response.raise_for_status()
            body = response.json()
            choices = body.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                raise _EmptyResponseError("OpenRouter response did not contain a completion choice")
            choice = choices[0]
            finish_reason = choice.get("finish_reason")
            message = choice.get("message") or {}
            content = message.get("content") if isinstance(message, dict) else ""
            if isinstance(content, list):
                text_parts = [
                    part.get("text")
                    for part in content
                    if isinstance(part, dict) and isinstance(part.get("text"), str)
                ]
                content = "".join(text_parts)
            if not isinstance(content, str):
                raise _EmptyResponseError(
                    "OpenRouter returned empty completion content or an unsupported shape"
                )
            text = content.strip()
            if not text:
                raise _EmptyResponseError("OpenRouter returned empty completion content")
            if finish_reason != "stop":
                raise _IncompleteResponseError(
                    f"OpenRouter completion is not usable (finish_reason={finish_reason})"
                )
            return response.status_code, text

        try:
            status_code, text = retry_with_backoff(
                _call,
                max_retries=self.max_retries,
                base_delay=1.0,
                should_retry=lambda exc: isinstance(
                    exc, (_TransientHTTPError, httpx.TimeoutException, httpx.TransportError)
                ),
                on_attempt=make_attempt_recorder(
                    self.usage_store, self.name, self.model_id, self.max_rpm, self.max_rpd
                ),
            )
        except Exception as exc:
            latency = round(1000.0 * (time.perf_counter() - started), 2)
            status = getattr(exc, "status_code", None)
            if isinstance(exc, httpx.HTTPStatusError):
                status = exc.response.status_code
            if isinstance(exc, CloudRateLimitError):
                usage_status = "rate_limited"
            elif isinstance(exc, _EmptyResponseError):
                usage_status = "empty_response"
            elif isinstance(exc, _IncompleteResponseError):
                usage_status = "incomplete_response"
            else:
                usage_status = "error"
            self.usage_store.record_usage(
                self.name,
                self.model_id,
                status=usage_status,
                http_status=status,
                latency_ms=latency,
                error_code=type(exc).__name__,
                counts_toward_quota=False,
            )
            raise

        latency = round(1000.0 * (time.perf_counter() - started), 2)
        self.usage_store.put_cached(cache_key, self.name, self.model_id, image_sha, {"text": text})
        self.usage_store.record_usage(
            self.name,
            self.model_id,
            status="ok",
            http_status=status_code,
            latency_ms=latency,
            counts_toward_quota=False,
        )
        return self._build_result(text, latency_ms=latency, cached=False)

    def _build_result(self, text: str, *, latency_ms: float, cached: bool) -> OCRResult:
        formatted = format_ocr_outputs(text)
        lines = [
            LinePrediction(
                bbox=[0.0, 0.0, 0.0, 0.0],
                text=line.strip(),
                conf=None,
                confidence_calibrated=False,
                lang=detect_script(line),
            )
            for line in formatted["verbatim"].splitlines()
            if line.strip()
        ]
        return OCRResult(
            engine=self.name,
            model_version=self.model_id,
            language=detect_script(formatted["verbatim"]),
            text_verbatim=formatted["verbatim"],
            text_normalized=formatted["normalized"],
            lines=lines,
            mean_confidence=None,
            confidence_calibrated=False,
            latency_ms={"total": latency_ms},
            cached=cached,
            provenance={"provider": "openrouter", "cached": cached, "zdr_required": True},
        )
