"""Mocked integration tests for NVIDIA Nemotron, Gemini Vision, rate limits, cache, and fallback."""
from __future__ import annotations

from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from engines.base import LinePrediction, OCRResult
from engines.cloud_utils import CloudPolicyError, CloudRateLimitError, CloudUsageStore
from engines.gemini_vision import GeminiVisionEngine
from engines.hybrid_router import HybridOCRPipeline, HybridRoutingConfig
from engines.nvidia_nemotron import NvidiaNemotronEngine


def _dummy_image() -> np.ndarray:
    img = np.full((80, 260, 3), 255, dtype=np.uint8)
    img[20:50, 20:200] = 30
    return img


class _DummyLocalEngine:
    name = "orus"

    def __init__(self, text: str = "অনিশ্চিত", conf: float = 0.45):
        self.text = text
        self.conf = conf

    def health_check(self):
        return {"engine": "orus", "offline_ready": True}

    def recognize(self, image_bgr, mode="page", fast=False):
        return OCRResult(
            engine="orus",
            model_version="Orus-OCR-test",
            language="bn",
            text_verbatim=self.text,
            text_normalized=self.text,
            lines=[
                LinePrediction(
                    bbox=[0.0, 0.0, 200.0, 60.0],
                    text=self.text,
                    conf=self.conf,
                    confidence_calibrated=True,
                    lang="bn",
                )
            ],
            mean_confidence=self.conf,
            confidence_calibrated=True,
            latency_ms={"total": 5.0},
        )


@pytest.mark.mocked
def test_missing_api_keys_and_privacy_gate(tmp_path):
    store = CloudUsageStore(tmp_path / "test.db")
    nv = NvidiaNemotronEngine(api_key="", usage_store=store)
    gm = GeminiVisionEngine(api_key="", usage_store=store)
    img = _dummy_image()

    with pytest.raises(CloudPolicyError):
        nv.recognize(img, allow_cloud=True, is_sensitive=False)
    with pytest.raises(CloudPolicyError):
        gm.recognize(img, allow_cloud=True, is_sensitive=False)
    # Sensitive documents blocked unless explicitly allowed
    nv_key = NvidiaNemotronEngine(api_key="nvapi-dummy", usage_store=store)
    with pytest.raises(CloudPolicyError):
        nv_key.recognize(img, allow_cloud=False, is_sensitive=True)


@pytest.mark.mocked
def test_nvidia_rate_limit_backoff_cache_and_secret_safety(tmp_path):
    store = CloudUsageStore(tmp_path / "nv.db")
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        assert request.headers["Authorization"] == "Bearer nvapi-secret-xyz"
        body = request.read()
        assert b'name="options"' in body
        assert b'application/json' in body
        assert b'"max_output_tokens":1024' in body
        if calls["count"] == 1:
            return httpx.Response(429, json={"detail": "rate limited"})
        return httpx.Response(200, json={"content": "বাংলা হস্তাক্ষর পরীক্ষা", "model": "nvidia/nemotron-3.5-parse"})

    transport = httpx.MockTransport(handler)
    nv = NvidiaNemotronEngine(
        api_key="nvapi-secret-xyz",
        max_rpm=2,
        max_rpd=5,
        max_retries=2,
        usage_store=store,
        transport=transport,
    )
    img = _dummy_image()
    res1 = nv.recognize(img, allow_cloud=True, is_sensitive=False)
    assert res1.text_verbatim == "বাংলা হস্তাক্ষর পরীক্ষা"
    assert res1.confidence_calibrated is False
    assert calls["count"] == 2  # 1 retry after 429

    # Duplicate image must hit SQLite cache without calling HTTP again
    res2 = nv.recognize(img, allow_cloud=True, is_sensitive=False)
    assert res2.cached is True
    assert calls["count"] == 2

    # Different image triggers local RPM limit after limit exhausted
    img2 = _dummy_image()
    img2[10:20, 10:20] = 0
    store.record_usage("nvidia_nemotron", "m", status="ok", cached=False)
    with pytest.raises(CloudRateLimitError):
        nv.recognize(img2, allow_cloud=True, is_sensitive=False)

    # Secret must never appear in health check
    health_str = str(nv.health_check())
    assert "nvapi-secret-xyz" not in health_str


@pytest.mark.mocked
def test_gemini_discovery_rate_limit_and_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_FALLBACK_MODELS", raising=False)
    store = CloudUsageStore(tmp_path / "gm.db")
    gen_calls = {"count": 0}

    class FakeModels:
        def list(self):
            return [
                SimpleNamespace(name="models/gemini-3-flash-preview", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/text-embedding-004", supported_actions=["embedContent"]),
            ]

        def generate_content(self, model, contents, config):
            gen_calls["count"] += 1
            assert model == "gemini-3-flash-preview"
            return SimpleNamespace(text="আমার বাংলা খাতা 123")

    gm = GeminiVisionEngine(
        api_key="gm-secret-token",
        max_rpm=1,
        max_rpd=5,
        usage_store=store,
        client_factory=lambda key: SimpleNamespace(models=FakeModels()),
    )
    discovered = gm.discover_available_models()
    assert "gemini-3-flash-preview" in discovered
    assert "text-embedding-004" not in discovered

    img = _dummy_image()
    res1 = gm.recognize(img, allow_cloud=True, is_sensitive=False)
    assert res1.text_verbatim == "আমার বাংলা খাতা 123"
    assert res1.cached is False
    assert gen_calls["count"] == 1

    # Duplicate image uses cache
    res2 = gm.recognize(img, allow_cloud=True, is_sensitive=False)
    assert res2.cached is True
    assert gen_calls["count"] == 1

    # Next distinct image hits RPM=1
    img2 = _dummy_image()
    img2[5:15, 5:15] = 0
    with pytest.raises(CloudRateLimitError):
        gm.recognize(img2, allow_cloud=True, is_sensitive=False)
    assert "gm-secret-token" not in str(gm.health_check())


@pytest.mark.mocked
def test_hybrid_local_fallback_when_cloud_fails(tmp_path):
    store = CloudUsageStore(tmp_path / "hyb.db")

    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "service unavailable"})

    def failing_gemini(key):
        class M:
            def list(self):
                return [SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"])]

            def generate_content(self, **kw):
                raise RuntimeError("429 RESOURCE_EXHAUSTED")

        return SimpleNamespace(models=M())

    pipeline = HybridOCRPipeline(
        orus_engine=_DummyLocalEngine(text="রবীন্দ্রনাথ", conf=0.50),
        nvidia_engine=NvidiaNemotronEngine(
            api_key="k1", max_retries=0, usage_store=store, transport=httpx.MockTransport(failing_handler)
        ),
        gemini_engine=GeminiVisionEngine(
            api_key="k2", max_retries=0, usage_store=store, client_factory=failing_gemini
        ),
        usage_store=store,
        routing_config=HybridRoutingConfig(conf_low=0.65, conf_high=0.85, offline_mode=False),
    )

    res = pipeline.process_image(_dummy_image(), allow_cloud=True, is_sensitive=False)
    # Even when both cloud providers fail, local result is returned cleanly
    assert res["final_text_verbatim"] == "রবীন্দ্রনাথ"
    assert res["chosen_source"] == "local:orus"
    assert res["human_verified"] is False
    assert "gemini" in res["routing"]["cloud_errors"]
    assert "nvidia" in res["routing"]["cloud_errors"]
