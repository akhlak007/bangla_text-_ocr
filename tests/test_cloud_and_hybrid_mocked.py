"""Mocked integration tests for NVIDIA Nemotron, Gemini Vision, rate limits, cache, and fallback."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from engines.base import LinePrediction, OCRResult
from engines.cloud_utils import CloudPolicyError, CloudRateLimitError, CloudUsageStore
from engines.gemini_vision import GeminiVisionEngine
from engines.hybrid_router import HybridOCRPipeline, HybridRoutingConfig
from engines.nvidia_nemotron import NvidiaNemotronEngine
from engines.openrouter_vision import OpenRouterVisionEngine


def _dummy_image() -> np.ndarray:
    img = np.full((80, 260, 3), 255, dtype=np.uint8)
    img[20:50, 20:200] = 30
    return img


def test_atomic_quota_reservation_blocks_concurrent_overrun(tmp_path):
    store = CloudUsageStore(tmp_path / "atomic_quota.db")

    def reserve() -> str:
        try:
            store.reserve_attempt("openrouter", "model", max_rpm=1, max_rpd=1, attempt=0)
            return "reserved"
        except CloudRateLimitError:
            return "blocked"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _index: reserve(), range(2)))
    assert sorted(results) == ["blocked", "reserved"]
    assert store.summary()["by_provider"]["openrouter"]["today_calls"] == 1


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
    op = OpenRouterVisionEngine(api_key="", usage_store=store)
    img = _dummy_image()

    with pytest.raises(CloudPolicyError):
        nv.recognize(img, allow_cloud=True, is_sensitive=False)
    with pytest.raises(CloudPolicyError):
        gm.recognize(img, allow_cloud=True, is_sensitive=False)
    with pytest.raises(CloudPolicyError):
        op.recognize(img, allow_cloud=True, is_sensitive=False)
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
def test_openrouter_vision_privacy_payload_cache_and_secret_safety(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    monkeypatch.delenv("OPENROUTER_URL", raising=False)
    monkeypatch.delenv("OPENROUTER_MAX_TOKENS", raising=False)
    store = CloudUsageStore(tmp_path / "openrouter.db")
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        assert request.headers["Authorization"] == "Bearer sk-or-test-secret"
        payload = __import__("json").loads(request.content)
        assert payload["model"] == "google/gemini-3-flash-preview"
        assert payload["provider"] == {"zdr": True, "data_collection": "deny"}
        parts = payload["messages"][0]["content"]
        assert parts[0]["type"] == "text"
        assert parts[1]["type"] == "image_url"
        assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
        assert "sk-or-test-secret" not in request.content.decode("utf-8")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "বাংলা লেখা\nSecond line"},
                    }
                ]
            },
        )

    engine = OpenRouterVisionEngine(
        api_key="sk-or-test-secret",
        usage_store=store,
        transport=httpx.MockTransport(handler),
    )
    image = _dummy_image()
    first = engine.recognize(image, allow_cloud=True, is_sensitive=False)
    second = engine.recognize(image, allow_cloud=True, is_sensitive=False)

    assert first.text_verbatim == "বাংলা লেখা\nSecond line"
    assert second.cached is True
    assert calls["count"] == 1
    assert "sk-or-test-secret" not in str(engine.health_check())
    assert b"sk-or-test-secret" not in (tmp_path / "openrouter.db").read_bytes()


@pytest.mark.mocked
def test_openrouter_privacy_gates_and_endpoint_validation(tmp_path):
    store = CloudUsageStore(tmp_path / "openrouter_gate.db")
    engine = OpenRouterVisionEngine(api_key="sk-or-gate", usage_store=store)
    image = _dummy_image()

    with pytest.raises(CloudPolicyError):
        engine.recognize(image, allow_cloud=False, is_sensitive=True)
    with pytest.raises(CloudPolicyError):
        engine.recognize(image, allow_cloud=False, is_sensitive=False)
    with pytest.raises(CloudPolicyError):
        engine.recognize(image, allow_cloud=True, is_sensitive=False, offline_mode=True)

    with pytest.raises(ValueError, match="OPENROUTER_URL"):
        OpenRouterVisionEngine(api_key="k", endpoint="http://openrouter.ai/api/v1/chat/completions")
    with pytest.raises(ValueError, match="OPENROUTER_URL"):
        OpenRouterVisionEngine(api_key="k", endpoint="https://attacker.example/collect")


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
        openrouter_engine=OpenRouterVisionEngine(
            api_key="k0", max_retries=0, usage_store=store, transport=httpx.MockTransport(failing_handler)
        ),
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
    # Even when all cloud providers fail, local result is returned cleanly
    assert res["final_text_verbatim"] == "রবীন্দ্রনাথ"
    assert res["chosen_source"] == "local:orus"
    assert res["human_verified"] is False
    assert "openrouter" in res["routing"]["cloud_errors"]
    assert "gemini" not in res["routing"]["cloud_errors"]
    assert "nvidia" not in res["routing"]["cloud_errors"]

    with pytest.raises(ValueError, match="Unsupported cloud_provider"):
        pipeline.process_image(_dummy_image(), allow_cloud=True, is_sensitive=False, cloud_provider="bogus")


@pytest.mark.mocked
def test_hybrid_explicit_provider_restricts_cloud_attempts(tmp_path):
    store = CloudUsageStore(tmp_path / "hyb_provider.db")
    calls = {"openrouter": 0, "nvidia": 0, "gemini": 0}

    def or_handler(request: httpx.Request) -> httpx.Response:
        calls["openrouter"] += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ক্লাউড আউটপুট"}, "finish_reason": "stop"}],
                "model": "test-model",
            },
        )

    def nv_handler(request: httpx.Request) -> httpx.Response:
        calls["nvidia"] += 1
        return httpx.Response(503, json={"error": "unavailable"})

    class GeminiModels:
        def list(self):
            return [SimpleNamespace(name="models/gemini-3-flash-preview", supported_actions=["generateContent"])]

        def generate_content(self, model, contents, config):
            calls["gemini"] += 1
            return SimpleNamespace(text="ক্লাউড আউটপুট")

    pipeline = HybridOCRPipeline(
        orus_engine=_DummyLocalEngine(text="", conf=0.10),
        openrouter_engine=OpenRouterVisionEngine(
            api_key="k0", max_retries=0, usage_store=store, transport=httpx.MockTransport(or_handler)
        ),
        nvidia_engine=NvidiaNemotronEngine(
            api_key="k1", max_retries=0, usage_store=store, transport=httpx.MockTransport(nv_handler)
        ),
        gemini_engine=GeminiVisionEngine(
            api_key="k2",
            max_retries=0,
            usage_store=store,
            client_factory=lambda key: SimpleNamespace(models=GeminiModels()),
        ),
        usage_store=store,
        routing_config=HybridRoutingConfig(conf_low=0.65, conf_high=0.85, offline_mode=False),
    )

    for blocked_provider in ("gemini", "nvidia"):
        with pytest.raises(ValueError, match="Unsupported cloud_provider"):
            pipeline.process_image(
                _dummy_image(),
                allow_cloud=True,
                is_sensitive=False,
                cloud_provider=blocked_provider,
            )

    res = pipeline.process_image(
        _dummy_image(), allow_cloud=True, is_sensitive=False, cloud_provider="openrouter"
    )
    assert calls == {"openrouter": 1, "nvidia": 0, "gemini": 0}
    assert res["chosen_source"] == "cloud:openrouter"


@pytest.mark.mocked
def test_force_cloud_verification_uses_successful_cloud_result(tmp_path):
    """The UI's force option must override a plausible but incorrect local result."""
    store = CloudUsageStore(tmp_path / "forced_cloud.db")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": "সম্পূর্ণ সঠিক ক্লাউড লেখা"},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    pipeline = HybridOCRPipeline(
        orus_engine=_DummyLocalEngine(text="ভুল কিন্তু আত্মবিশ্বাসী", conf=0.75),
        openrouter_engine=OpenRouterVisionEngine(
            api_key="test-key",
            max_retries=0,
            usage_store=store,
            transport=httpx.MockTransport(handler),
        ),
        usage_store=store,
        routing_config=HybridRoutingConfig(conf_low=0.70, offline_mode=False),
    )

    result = pipeline.process_image(
        _dummy_image(),
        allow_cloud=True,
        is_sensitive=False,
        force_cloud=True,
        cloud_provider="openrouter",
    )

    assert result["routing"]["cloud_used"] == "openrouter"
    assert result["chosen_source"] == "cloud:openrouter"
    assert result["final_text_verbatim"] == "সম্পূর্ণ সঠিক ক্লাউড লেখা"


@pytest.mark.mocked
def test_openrouter_retry_empty_response_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)
    store = CloudUsageStore(tmp_path / "openrouter_empty.db")
    calls = {"count": 0}

    def retry_handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(429, json={"error": "rate_limit"})
        if calls["count"] == 2:
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": None}]})
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "পরীক্ষিত লেখা"}}]},
        )

    engine = OpenRouterVisionEngine(
        api_key="sk-or-test-empty",
        max_rpm=10,
        max_rpd=10,
        max_retries=1,
        usage_store=store,
        transport=httpx.MockTransport(retry_handler),
    )
    img = _dummy_image()
    with pytest.raises(RuntimeError, match="empty completion"):
        engine.recognize(img, allow_cloud=True, is_sensitive=False)
    assert calls["count"] == 2

    # The empty response must not be cached; the next request retries and succeeds.
    r_ok = engine.recognize(img, allow_cloud=True, is_sensitive=False)
    assert r_ok.text_verbatim == "পরীক্ষিত লেখা"
    assert calls["count"] == 3

    r_cached = engine.recognize(img, allow_cloud=True, is_sensitive=False)
    assert r_cached.cached is True
    assert calls["count"] == 3

    summary = store.summary()["by_provider"]["openrouter"]
    assert summary["today_calls"] == 3  # retry attempt + empty response + success
    assert summary["failures"] == 1
    assert summary["live_ok"] == 1


@pytest.mark.mocked
def test_openrouter_incomplete_completion_is_not_cached(tmp_path):
    store = CloudUsageStore(tmp_path / "openrouter_truncated.db")
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "length", "message": {"content": "অসম্পূর্ণ"}}]},
        )

    engine = OpenRouterVisionEngine(
        api_key="sk-or-test-truncated",
        usage_store=store,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(RuntimeError, match="not usable"):
        engine.recognize(_dummy_image(), allow_cloud=True, is_sensitive=False)
    with pytest.raises(RuntimeError, match="not usable"):
        engine.recognize(_dummy_image(), allow_cloud=True, is_sensitive=False)
    assert calls["count"] == 2


@pytest.mark.mocked
def test_openrouter_rate_limit_counts_attempts_and_ignores_rejections(tmp_path):
    store = CloudUsageStore(tmp_path / "openrouter_rl.db")
    calls = {"count": 0}

    def always_429(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(429, json={"error": "rate_limit"})

    engine = OpenRouterVisionEngine(
        api_key="sk-or-test-rl",
        max_rpm=4,
        max_rpd=10,
        max_retries=1,
        usage_store=store,
        transport=httpx.MockTransport(always_429),
    )
    for offset in (0, 5):
        img = _dummy_image()
        img[offset : offset + 4, offset : offset + 4] = offset + 10
        with pytest.raises(RuntimeError):
            engine.recognize(img, allow_cloud=True, is_sensitive=False)

    img3 = _dummy_image()
    img3[12:16, 12:16] = 20
    with pytest.raises(CloudRateLimitError):
        engine.recognize(img3, allow_cloud=True, is_sensitive=False)

    # The local rejection must not be counted as provider usage.
    assert calls["count"] == 4
    summary = store.summary()["by_provider"]["openrouter"]
    assert summary["today_calls"] == 4
    assert summary["minute_calls"] == 4
    assert summary["failures"] == 2

    with pytest.raises(CloudRateLimitError):
        engine.recognize(img3, allow_cloud=True, is_sensitive=False)
