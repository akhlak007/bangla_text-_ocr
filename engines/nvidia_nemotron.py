"""NVIDIA Nemotron 3.5 Parse API adapter (optional cloud fallback)."""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any

import httpx

from engines.base import BaseOCREngine, LinePrediction, OCRResult
from engines.cloud_utils import (
    CloudPolicyError,
    CloudRateLimitError,
    CloudUsageStore,
    encode_png_bytes,
    retry_with_backoff,
)
from verification.bengali_text import detect_script, format_ocr_outputs

DEFAULT_NVIDIA_URL = "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-parse/parse"


def _strip_layout_markup(markdown_text: str) -> str:
    """Convert Nemotron Markdown/layout tokens to clean plain text while keeping reading order."""
    # Remove Nemotron bbox/class tags if raw tokens appear, without altering actual text
    cleaned = re.sub(r"<x_[\d.]+>|<y_[\d.]+>|\[class:[^\]]+\]", "", markdown_text)
    lines = [ln.strip() for ln in cleaned.splitlines()]
    return "\n".join(ln for ln in lines if ln)


class _TransientHTTPError(RuntimeError):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


class NvidiaNemotronEngine(BaseOCREngine):
    """Adapter for NVIDIA Nemotron 3.5 Parse REST endpoint."""

    name = "nvidia_nemotron"
    model_id = "nvidia/nemotron-3.5-parse"

    def __init__(
        self,
        api_key: str | None = None,
        endpoint: str | None = None,
        max_rpm: int | None = None,
        max_rpd: int | None = None,
        timeout_sec: float | None = None,
        max_output_tokens: int | None = None,
        max_retries: int = 2,
        usage_store: CloudUsageStore | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.api_key = api_key if api_key is not None else os.environ.get("NVIDIA_API_KEY", "")
        self.endpoint = endpoint or os.environ.get("NVIDIA_PARSE_URL") or DEFAULT_NVIDIA_URL
        self.max_rpm = max_rpm or int(os.environ.get("NVIDIA_MAX_RPM", "10"))
        self.max_rpd = max_rpd or int(os.environ.get("NVIDIA_MAX_RPD", "100"))
        self.timeout_sec = timeout_sec or float(os.environ.get("NVIDIA_TIMEOUT_SEC", "45"))
        self.max_output_tokens = max_output_tokens or int(
            os.environ.get("NVIDIA_MAX_OUTPUT_TOKENS", "1024")
        )
        self.max_retries = max_retries
        self.usage_store = usage_store or CloudUsageStore()
        self._transport = transport

    def health_check(self) -> dict[str, Any]:
        key_present = bool(self.api_key and self.api_key.strip())
        ok_rate, rate_msg = self.usage_store.check_rate_limits(self.name, self.max_rpm, self.max_rpd)
        return {
            "engine": self.name,
            "model_id": self.model_id,
            "endpoint": self.endpoint,
            "api_key_configured": key_present,
            "rate_limit_ok": ok_rate,
            "rate_limit_message": rate_msg,
            "max_rpm": self.max_rpm,
            "max_rpd": self.max_rpd,
            "max_output_tokens": self.max_output_tokens,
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
            raise CloudPolicyError("Offline mode is active; NVIDIA cloud call blocked.")
        if is_sensitive and not allow_cloud:
            raise CloudPolicyError(
                "Cloud processing disabled by default for sensitive documents; explicit permission required."
            )
        if not allow_cloud:
            raise CloudPolicyError("Explicit cloud authorization (allow_cloud=True) is required.")
        if not self.api_key or not self.api_key.strip():
            raise CloudPolicyError("NVIDIA_API_KEY is not configured.")

        png_bytes = encode_png_bytes(image_bgr)
        img_sha = self.usage_store.hash_image(png_bytes)
        cache_key = self.usage_store.make_cache_key(self.name, self.model_id, img_sha)
        cached_payload = self.usage_store.get_cached(cache_key)
        if cached_payload is not None:
            self.usage_store.record_usage(self.name, self.model_id, status="ok", cached=True)
            return self._parse_payload(cached_payload, latency_ms=0.0, cached=True)

        allowed, reason = self.usage_store.check_rate_limits(self.name, self.max_rpm, self.max_rpd)
        if not allowed:
            self.usage_store.record_usage(
                self.name, self.model_id, status="rate_limited", http_status=429, error_code="local_rate_limit"
            )
            raise CloudRateLimitError(reason or "NVIDIA rate limit exceeded")

        t0 = time.perf_counter()

        def _call() -> tuple[int, dict[str, Any]]:
            headers = {
                "Authorization": f"Bearer {self.api_key.strip()}",
                "Accept": "application/json",
            }
            options = json.dumps(
                {"decoding": {"max_output_tokens": self.max_output_tokens}},
                separators=(",", ":"),
            )
            files = {
                "document": ("document.png", png_bytes, "image/png"),
                "options": (None, options, "application/json"),
            }
            client_kwargs: dict[str, Any] = {"timeout": self.timeout_sec}
            if self._transport is not None:
                client_kwargs["transport"] = self._transport
            with httpx.Client(**client_kwargs) as client:
                resp = client.post(self.endpoint, headers=headers, files=files)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise _TransientHTTPError(resp.status_code, f"NVIDIA HTTP {resp.status_code}")
            resp.raise_for_status()
            return resp.status_code, resp.json()

        try:
            status_code, payload = retry_with_backoff(
                _call,
                max_retries=self.max_retries,
                base_delay=1.0,
                should_retry=lambda e: isinstance(e, (_TransientHTTPError, httpx.TimeoutException, httpx.TransportError)),
            )
        except Exception as exc:
            latency = round(1000.0 * (time.perf_counter() - t0), 2)
            http_status = getattr(exc, "status_code", None)
            if isinstance(exc, httpx.HTTPStatusError):
                http_status = exc.response.status_code
            self.usage_store.record_usage(
                self.name,
                self.model_id,
                status="error",
                http_status=http_status,
                latency_ms=latency,
                error_code=type(exc).__name__,
            )
            raise

        latency = round(1000.0 * (time.perf_counter() - t0), 2)
        self.usage_store.put_cached(cache_key, self.name, self.model_id, img_sha, payload)
        self.usage_store.record_usage(
            self.name, self.model_id, status="ok", http_status=status_code, latency_ms=latency
        )
        return self._parse_payload(payload, latency_ms=latency, cached=False)

    def _parse_payload(self, payload: dict[str, Any], latency_ms: float, cached: bool) -> OCRResult:
        lines: list[LinePrediction] = []
        raw_texts: list[str] = []

        # Support both documented content string and structured pages/elements
        if isinstance(payload.get("data"), dict) and isinstance(payload["data"].get("pages"), list):
            for page in payload["data"]["pages"]:
                for elem in page.get("elements", []):
                    txt = _strip_layout_markup(str(elem.get("text", "")))
                    if not txt:
                        continue
                    bbox = elem.get("bbox") or [0.0, 0.0, 0.0, 0.0]
                    lines.append(
                        LinePrediction(
                            bbox=[float(v) for v in bbox[:4]],
                            text=txt,
                            conf=None,
                            confidence_calibrated=False,
                            lang=detect_script(txt),
                        )
                    )
                    raw_texts.append(txt)
                if not raw_texts and page.get("markdown"):
                    raw_texts.append(_strip_layout_markup(str(page["markdown"])))
        elif payload.get("content"):
            txt = _strip_layout_markup(str(payload["content"]))
            raw_texts.append(txt)
            for ln in txt.splitlines():
                if ln.strip():
                    lines.append(
                        LinePrediction(
                            bbox=[0.0, 0.0, 0.0, 0.0],
                            text=ln.strip(),
                            conf=None,
                            confidence_calibrated=False,
                            lang=detect_script(ln),
                        )
                    )

        full_text = "\n".join(raw_texts).strip()
        formatted = format_ocr_outputs(full_text)
        return OCRResult(
            engine=self.name,
            model_version=str(payload.get("model", self.model_id)),
            language=detect_script(formatted["verbatim"]),
            text_verbatim=formatted["verbatim"],
            text_normalized=formatted["normalized"],
            lines=lines,
            mean_confidence=None,
            confidence_calibrated=False,
            latency_ms={"total": latency_ms},
            cached=cached,
            provenance={"provider": "nvidia", "cached": cached},
        )
