"""Tests for FastAPI endpoints, authentication, upload validation, feedback HITL, and DB rollback."""
from __future__ import annotations

import io
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from engines.base import LinePrediction, OCRResult
from engines.cloud_utils import CloudUsageStore
from engines.bengali_word_ocr_engine import BengaliWordOCRReadinessError
from engines.hybrid_router import HybridOCRPipeline, HybridRoutingConfig


class _StubOrus:
    name = "orus"
    rec_model_path = Path("models/orus/orus_rec.onnx")
    det_model_path = Path("models/orus/det.onnx")
    weights_dir = Path("models/orus")

    def weights_status(self):
        return {"rec_exists": True, "det_exists": True, "offline_ready": True}

    def health_check(self):
        return {"engine": "orus", "offline_ready": True}

    def recognize(self, image_bgr, mode="page", fast=False):
        return OCRResult(
            engine="orus",
            model_version="Orus-OCR-1.0-alpha",
            language="bn+en",
            text_verbatim="বাংলা ও English",
            text_normalized="বাংলা ও English",
            lines=[
                LinePrediction(
                    bbox=[5.0, 5.0, 120.0, 35.0],
                    text="বাংলা ও English",
                    conf=0.91,
                    confidence_calibrated=True,
                    lang="bn+en",
                )
            ],
            handwritten="Yes",
            handwritten_score=0.88,
            mean_confidence=0.91,
            confidence_calibrated=True,
            latency_ms={"total": 12.0},
        )


class _StubBengaliWord:
    name = "bengali_word_ocr"

    def health_check(self):
        return {"engine": self.name, "offline_ready": True}

    def recognize(self, image_bgr, mode="page", **kwargs):
        return OCRResult(
            engine=self.name,
            model_version="bengali-word-test",
            language="bn",
            text_verbatim="নির্বাচিত বাংলা মডেল",
            text_normalized="নির্বাচিত বাংলা মডেল",
            lines=[
                LinePrediction(
                    bbox=[5.0, 5.0, 120.0, 35.0],
                    text="নির্বাচিত বাংলা মডেল",
                    conf=0.87,
                    confidence_calibrated=False,
                    lang="bn",
                )
            ],
            handwritten="Yes",
            mean_confidence=0.87,
            latency_ms={"total": 10.0},
        )


class _UnavailableBengaliWord(_StubBengaliWord):
    def recognize(self, image_bgr, mode="page", **kwargs):
        raise BengaliWordOCRReadinessError("test model is not ready")


def _png_bytes() -> bytes:
    img = np.full((60, 160, 3), 245, dtype=np.uint8)
    cv2.putText(img, "Test", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (10, 10, 10), 2)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_rest_api_endpoints_and_security(tmp_path, monkeypatch):
    monkeypatch.setenv("OCR_ADMIN_TOKEN", "super-secret-admin-token")
    db_path = tmp_path / "api_test.db"
    store = CloudUsageStore(db_path=db_path)
    pipeline = HybridOCRPipeline(
        orus_engine=_StubOrus(),  # type: ignore
        bengali_word_engine=_StubBengaliWord(),  # type: ignore
        usage_store=store,
        routing_config=HybridRoutingConfig(offline_mode=True),
    )
    app = create_app(db_path=db_path, pipeline=pipeline)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert "openrouter" in health.json()["engines"]
    assert health.json()["engines"]["bengali_word_ocr"]["offline_ready"] is True
    assert "gemini" not in health.json()["engines"]
    assert "nvidia" not in health.json()["engines"]
    assert client.get("/models").status_code == 200
    assert client.get("/metrics").status_code == 200
    api_usage = client.get("/api-usage")
    assert api_usage.status_code == 200
    assert set(api_usage.json()["providers"]) == {"openrouter"}
    assert client.get("/training/status").status_code == 200

    # Corrupt upload rejected
    bad = client.post("/ocr", files={"file": ("bad.png", b"corrupt", "image/png")})
    assert bad.status_code == 400

    # Invalid cloud_provider rejected
    png = _png_bytes()
    bad_prov = client.post(
        "/ocr",
        files={"file": ("sample.png", io.BytesIO(png), "image/png")},
        data={"cloud_provider": "invalid_provider"},
    )
    assert bad_prov.status_code == 400
    for blocked_provider in ("gemini", "nvidia"):
        blocked = client.post(
            "/ocr",
            files={"file": ("sample.png", io.BytesIO(png), "image/png")},
            data={"cloud_provider": blocked_provider},
        )
        assert blocked.status_code == 400

    bad_local = client.post(
        "/ocr",
        files={"file": ("sample.png", io.BytesIO(png), "image/png")},
        data={"local_engine": "unknown"},
    )
    assert bad_local.status_code == 400

    # Valid OCR upload
    ok = client.post("/ocr", files={"file": ("sample.png", io.BytesIO(png), "image/png")})
    assert ok.status_code == 200
    data = ok.json()
    assert data["final_text_verbatim"] == "বাংলা ও English"
    assert data["human_verified"] is False

    selected = client.post(
        "/ocr",
        files={"file": ("sample.png", io.BytesIO(png), "image/png")},
        data={"local_engine": "bengali_word_ocr", "mode": "line"},
    )
    assert selected.status_code == 200
    assert selected.json()["chosen_source"] == "local:bengali_word_ocr"
    assert selected.json()["final_text_verbatim"] == "নির্বাচিত বাংলা মডেল"

    # Batch OCR
    batch = client.post(
        "/ocr/batch",
        files=[
            ("files", ("a.png", io.BytesIO(png), "image/png")),
            ("files", ("bad.png", io.BytesIO(b"xxx"), "image/png")),
        ],
    )
    assert batch.status_code == 200
    assert batch.json()["items"][0]["ok"] is True
    assert batch.json()["items"][1]["ok"] is False

    selected_batch = client.post(
        "/ocr/batch",
        files=[("files", ("a.png", io.BytesIO(png), "image/png"))],
        data={"local_engine": "bengali_word_ocr", "mode": "line"},
    )
    assert selected_batch.status_code == 200
    assert selected_batch.json()["items"][0]["result"]["chosen_source"] == "local:bengali_word_ocr"

    # Optional-engine readiness failures are explicit for single and batch calls.
    original_bengali = app.state.htr_state.pipeline.bengali_word
    app.state.htr_state.pipeline.bengali_word = _UnavailableBengaliWord()
    unavailable = client.post(
        "/ocr",
        files={"file": ("sample.png", io.BytesIO(png), "image/png")},
        data={"local_engine": "bengali_word_ocr", "mode": "line"},
    )
    assert unavailable.status_code == 503
    assert "not ready" in unavailable.json()["detail"]
    unavailable_batch = client.post(
        "/ocr/batch",
        files=[("files", ("a.png", io.BytesIO(png), "image/png"))],
        data={"local_engine": "bengali_word_ocr", "mode": "line"},
    )
    assert unavailable_batch.status_code == 200
    assert unavailable_batch.json()["items"][0]["error_type"] == "engine_not_ready"
    app.state.htr_state.pipeline.bengali_word = original_bengali

    # Verify endpoint
    v = client.post(
        "/ocr/verify",
        json={"local_text": "বাংলা লেখা", "cloud_text": "বাংলা লেখন", "reference_text": "বাংলা লেখা"},
    )
    assert v.status_code == 200
    assert v.json()["metrics_against_reference"]["cer"] == 0.0

    # Feedback & HITL training eligibility guard
    fb = client.post(
        "/feedback",
        json={
            "image_sha256": data["image_sha256"],
            "line_index": 0,
            "bbox": [5.0, 5.0, 120.0, 35.0],
            "local_prediction": "বাংলা ও English",
            "corrected_text": "বাংলা ও English",
            "source_model": data["provenance"]["local_primary"]["model_version"],
            "verification_status": "verified",
            "consent_given": False,  # no consent -> must NOT be training eligible
            "training_eligible": True,
        },
    )
    assert fb.status_code == 200
    item = fb.json()["item"]
    assert item["verification_status"] == "pending"
    assert item["consent_given"] is False
    assert item["training_eligible"] is False

    # Grant consent -> now eligible
    assert client.patch(f"/feedback/{item['id']}", json={"consent_given": True}).status_code == 401
    upd = client.patch(
        f"/feedback/{item['id']}",
        headers={"X-Admin-Token": "super-secret-admin-token"},
        json={
            "verification_status": "verified",
            "consent_given": True,
            "training_eligible": True,
        },
    )
    assert upd.status_code == 200
    assert upd.json()["item"]["training_eligible"] is True
    assert client.get("/feedback").status_code == 401
    eligible = client.get(
        "/feedback",
        headers={"X-Admin-Token": "super-secret-admin-token"},
        params={"only_training_eligible": "true"},
    )
    assert eligible.status_code == 200
    assert eligible.json()["count"] == 1
    assert eligible.json()["items"][0]["id"] == item["id"]

    datasets = client.get("/datasets")
    assert datasets.status_code == 200
    assert datasets.json()["verified_feedback_count"] == 1

    # Cached source documents are reviewer-only.
    image_name = data["stored_image_ref"].rsplit("/", 1)[-1]
    assert client.get(f"/images/{image_name}").status_code == 401
    assert client.get(
        f"/images/{image_name}", headers={"X-Admin-Token": "super-secret-admin-token"}
    ).status_code == 200

    # Wildcard cross-origin access is not allowed.
    preflight = client.options(
        "/feedback",
        headers={
            "Origin": "https://attacker.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert preflight.headers.get("access-control-allow-origin") != "https://attacker.example"

    # Operational mode changes are privileged because disabling offline mode
    # can permit user-consented images to leave the machine.
    unauth_toggle = client.post("/config/offline-mode", json={"offline_mode": False})
    assert unauth_toggle.status_code == 401
    auth_toggle = client.post(
        "/config/offline-mode",
        headers={"X-Admin-Token": "super-secret-admin-token"},
        json={"offline_mode": False},
    )
    assert auth_toggle.status_code == 200
    assert auth_toggle.json()["offline_mode"] is False

    # Model switching requires authorization and rejects unknown versions.
    models = client.get("/models").json()["models"]
    assert models
    model_id = next(model["id"] for model in models if model["engine"] == "orus")
    assert client.post("/models/activate", json={"model_id": model_id}).status_code == 401
    gradet_id = next(model["id"] for model in models if model["engine"] == "gradet")
    unsupported = client.post(
        "/models/activate",
        headers={"X-Admin-Token": "super-secret-admin-token"},
        json={"model_id": gradet_id},
    )
    assert unsupported.status_code == 409
    missing_model = client.post(
        "/models/activate",
        headers={"X-Admin-Token": "super-secret-admin-token"},
        json={"model_id": "missing"},
    )
    assert missing_model.status_code == 404

    missing_record = app.state.htr_state.db.register_model(
        engine="orus",
        version="missing-test-model",
        path=str(tmp_path / "missing.onnx"),
    )
    missing_path = client.post(
        "/models/activate",
        headers={"X-Admin-Token": "super-secret-admin-token"},
        json={"model_id": missing_record["id"]},
    )
    assert missing_path.status_code == 400
    assert app.state.htr_state.db.get_model(missing_record["id"])["is_active"] is False

    # Batch limit is enforced before file processing.
    too_many = client.post(
        "/ocr/batch",
        files=[("files", (f"{i}.png", io.BytesIO(png), "image/png")) for i in range(21)],
    )
    assert too_many.status_code == 400

    # Training auth enforced
    unauth = client.post("/training/start", json={"engine": "orus", "steps": 2, "dry_run": True})
    assert unauth.status_code == 401
    auth_ok = client.post(
        "/training/start",
        headers={"X-Admin-Token": "super-secret-admin-token"},
        json={"engine": "orus", "steps": 2, "dry_run": True},
    )
    assert auth_ok.status_code == 200
    job_id = auth_ok.json()["job"]["id"]
    cancel_unauth = client.post("/training/cancel", json={"job_id": job_id})
    assert cancel_unauth.status_code == 401
    cancel_ok = client.post(
        "/training/cancel",
        headers={"Authorization": "Bearer super-secret-admin-token"},
        json={"job_id": job_id},
    )
    assert cancel_ok.status_code == 200
    assert cancel_ok.json()["job"]["status"] == "cancelled"
