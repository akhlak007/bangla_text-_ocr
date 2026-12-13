"""FastAPI backend for the Adaptive Hybrid Bangla HTR System."""
from __future__ import annotations

import csv
import hashlib
import hmac
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from backend.database import AppDatabase
from engines.bengali_word_ocr_engine import (
    BengaliWordOCREngine,
    BengaliWordOCRReadinessError,
)
from engines.cloud_utils import CloudUsageStore
from engines.gradet_engine import GraDeTHTREngine
from engines.hybrid_router import (
    SUPPORTED_CLOUD_PROVIDERS,
    SUPPORTED_LOCAL_ENGINES,
    HybridOCRPipeline,
    HybridRoutingConfig,
)
from engines.openrouter_vision import OpenRouterVisionEngine
from engines.orus_engine import OrusOCREngine
from preprocessing.pipeline import PreprocessConfig, Preprocessor, load_image_preserving_original
from verification.bengali_text import align_words, compute_metrics, format_ocr_outputs

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
STORAGE_DIR = PROJECT_ROOT / "backend" / "storage"
UPLOAD_CACHE_DIR = STORAGE_DIR / "images"
VERIFIED_DIR = PROJECT_ROOT / "datasets" / "verified"
VERIFIED_LINES_DIR = VERIFIED_DIR / "lines"
REPORTS_DIR = PROJECT_ROOT / "reports"
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"


class VerifyRequest(BaseModel):
    local_text: str
    cloud_text: str | None = None
    reference_text: str | None = None


class FeedbackCreateRequest(BaseModel):
    image_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    line_index: int = 0
    bbox: list[float] | None = None
    local_prediction: str
    cloud_prediction: str | None = None
    cloud_provider: str | None = None
    corrected_text: str
    source_model: str = Field(min_length=1, pattern=r".*\S.*")
    dataset_license: str = "user-contributed"


class FeedbackUpdateRequest(BaseModel):
    corrected_text: str | None = None
    verification_status: str | None = Field(default=None, pattern="^(pending|verified|rejected)$")
    consent_given: bool | None = None
    training_eligible: bool | None = None
    dataset_license: str | None = None


class TrainingStartRequest(BaseModel):
    engine: str = Field(default="orus", pattern="^(orus|gradet)$")
    steps: int = Field(default=20, ge=1, le=50000)
    lr: float = Field(default=2e-5, gt=0.0, le=1e-1)
    batch_size: int = Field(default=4, ge=1, le=64)
    dataset_source: str = "verified"
    dry_run: bool = False


class TrainingCancelRequest(BaseModel):
    job_id: str


class OfflineToggleRequest(BaseModel):
    offline_mode: bool


class ModelActivateRequest(BaseModel):
    model_id: str


class AppState:
    def __init__(self, db_path: str | Path | None = None):
        UPLOAD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        VERIFIED_LINES_DIR.mkdir(parents=True, exist_ok=True)
        self.db = AppDatabase(db_path=db_path)
        self.usage_store = CloudUsageStore(db_path=self.db.db_path)
        self.offline_mode = os.environ.get("OFFLINE_MODE", "true").lower() == "true"
        self.allow_cloud_default = os.environ.get("ALLOW_CLOUD_DEFAULT", "false").lower() == "true"
        self.max_upload_bytes = int(os.environ.get("MAX_UPLOAD_MB", "20")) * 1024 * 1024

        self.orus = OrusOCREngine(threads=int(os.environ.get("OCR_CPU_THREADS", "4")))
        self.gradet = GraDeTHTREngine()
        self.bengali_word = BengaliWordOCREngine(
            weights_dir=os.environ.get("BENGALI_WORD_OCR_WEIGHTS_DIR") or None,
            vocab_path=os.environ.get("BENGALI_WORD_OCR_VOCAB_PATH") or None,
            threads=int(
                os.environ.get(
                    "BENGALI_WORD_OCR_THREADS",
                    os.environ.get("OCR_CPU_THREADS", "4"),
                )
            ),
        )
        self.openrouter = OpenRouterVisionEngine(usage_store=self.usage_store)
        self.pipeline = HybridOCRPipeline(
            orus_engine=self.orus,
            gradet_engine=self.gradet,
            bengali_word_engine=self.bengali_word,
            openrouter_engine=self.openrouter,
            usage_store=self.usage_store,
            routing_config=HybridRoutingConfig(
                conf_high=float(os.environ.get("HYBRID_CONF_HIGH", "0.85")),
                conf_low=float(os.environ.get("HYBRID_CONF_LOW", "0.70")),
                offline_mode=self.offline_mode,
                allow_cloud_default=self.allow_cloud_default,
            ),
        )
        self.training_procs: dict[str, subprocess.Popen[str]] = {}
        self._seed_initial_registry()

    def _seed_initial_registry(self) -> None:
        orus_status = self.orus.weights_status()
        if orus_status["rec_exists"] and not any(
            m["engine"] == "orus" and m["version"] == self.orus.model_version
            for m in self.db.list_models()
        ):
            self.db.register_model(
                engine="orus",
                version=self.orus.model_version,
                path=str(self.orus.rec_model_path),
                base_model="Indra OCR 1.1",
                is_active=True,
                status="pretrained",
                notes="Primary CPU-first local recognizer (1.76M params, non-commercial license)",
            )
        gradet_status = self.gradet.health_check()
        if not any(m["engine"] == "gradet" for m in self.db.list_models()):
            self.db.register_model(
                engine="gradet",
                version="GraDeT-HTR-adapter",
                path=str(self.gradet.weights_path),
                base_model="DTrOCR (ViT + GPT-2 + BnGraphemizer)",
                is_active=False,
                status="weights_available" if gradet_status["weights_available"] else "requires_author_weights",
                notes=gradet_status["note"],
            )
        bengali_status = self.bengali_word.health_check()
        # register_model updates the existing engine/version record, so readiness
        # stays current when optional artifacts are installed after first launch.
        self.db.register_model(
            engine="bengali_word_ocr",
            version=self.bengali_word.model_version,
            path=str(self.bengali_word.weights_dir),
            base_model="DenseNet121 + BiGRU CTC",
            is_active=False,
            status="ready_local" if bengali_status["offline_ready"] else "unavailable",
            notes="Selectable offline Bengali word/line recognizer trained on BanglaWriting.",
        )


def create_app(db_path: str | Path | None = None, pipeline: HybridOCRPipeline | None = None) -> FastAPI:
    state = AppState(db_path=db_path)
    if pipeline is not None:
        state.pipeline = pipeline
        state.orus = pipeline.orus
        state.gradet = pipeline.gradet
        state.bengali_word = pipeline.bengali_word
        state.openrouter = pipeline.openrouter

    app = FastAPI(
        title="Adaptive Hybrid Bangla HTR API",
        version="1.0.0",
        description="Local-first Bengali & English handwriting recognition with gated cloud fallback and HITL learning.",
    )
    app.state.htr_state = state

    allowed_origins = [
        origin.strip()
        for origin in os.environ.get(
            "CORS_ALLOW_ORIGINS",
            "http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:5173,http://localhost:5173",
        ).split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def require_admin_auth(
        x_admin_token: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> None:
        expected = os.environ.get("OCR_ADMIN_TOKEN", "").strip()
        if not expected:
            raise HTTPException(
                status_code=503,
                detail="Training authorization token (OCR_ADMIN_TOKEN) is not configured on the server.",
            )
        token = x_admin_token
        if not token and authorization and authorization.lower().startswith("bearer "):
            token = authorization[7:].strip()
        if not token or not hmac.compare_digest(token, expected):
            raise HTTPException(status_code=401, detail="Invalid or missing training authorization token.")

    async def _read_and_validate_upload(upload: UploadFile) -> tuple[bytes, np.ndarray, str]:
        filename = upload.filename or "upload.png"
        ext = Path(filename).suffix.lower()
        if ext and ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
            )
        raw = await upload.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(raw) > state.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds upload limit of {state.max_upload_bytes // (1024 * 1024)} MB.",
            )
        try:
            bgr, _ = load_image_preserving_original(raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Corrupt or unreadable image: {exc}") from exc
        sha = hashlib.sha256(raw).hexdigest()
        stored_path = UPLOAD_CACHE_DIR / f"{sha}.png"
        if not stored_path.exists():
            cv2.imwrite(str(stored_path), bgr)
        return raw, bgr, sha

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "offline_mode": state.offline_mode,
            "engines": {
                "orus": state.orus.health_check(),
                "gradet": state.gradet.health_check(),
                "bengali_word_ocr": state.bengali_word.health_check(),
                "openrouter": state.openrouter.health_check(),
            },
        }

    @app.post("/ocr")
    async def ocr_single(
        file: UploadFile = File(...),
        mode: str = Form("page"),
        fast: bool = Form(False),
        preset: str = Form("auto"),
        allow_cloud: bool = Form(False),
        is_sensitive: bool = Form(True),
        force_cloud: bool = Form(False),
        cloud_provider: str | None = Form(None),
        local_engine: str = Form("orus"),
    ) -> dict[str, Any]:
        if mode not in ("page", "line"):
            raise HTTPException(status_code=400, detail="mode must be 'page' or 'line'")
        if cloud_provider and cloud_provider not in SUPPORTED_CLOUD_PROVIDERS:
            raise HTTPException(
                status_code=400,
                detail=f"cloud_provider must be one of: {', '.join(SUPPORTED_CLOUD_PROVIDERS)}",
            )
        if local_engine not in SUPPORTED_LOCAL_ENGINES:
            raise HTTPException(
                status_code=400,
                detail=f"local_engine must be one of: {', '.join(SUPPORTED_LOCAL_ENGINES)}",
            )
        try:
            if preset != "auto":
                PreprocessConfig.from_preset(preset)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        _, bgr, sha = await _read_and_validate_upload(file)
        try:
            result = state.pipeline.process_image(
                bgr,
                mode=mode,
                fast=fast,
                preset=preset,
                allow_cloud=allow_cloud,
                is_sensitive=is_sensitive,
                offline_mode=state.offline_mode,
                force_cloud=force_cloud,
                cloud_provider=cloud_provider,
                local_engine=local_engine,
            )
        except (BengaliWordOCRReadinessError, FileNotFoundError, RuntimeError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        result["stored_image_ref"] = f"/images/{sha}.png"
        state.db.record_ocr_request(
            image_sha256=sha,
            engine=result["chosen_source"],
            mode=mode,
            language=result["language"],
            handwritten=result["handwritten"],
            mean_confidence=result["mean_confidence"],
            cloud_used=result["routing"]["cloud_used"],
            needs_review=result["needs_review"],
            latency_ms=result["latency_ms"].get("pipeline_total"),
        )
        return result

    @app.post("/ocr/batch")
    async def ocr_batch(
        files: list[UploadFile] = File(...),
        mode: str = Form("page"),
        fast: bool = Form(False),
        preset: str = Form("auto"),
        allow_cloud: bool = Form(False),
        is_sensitive: bool = Form(True),
        cloud_provider: str | None = Form(None),
        local_engine: str = Form("orus"),
    ) -> dict[str, Any]:
        if mode not in ("page", "line"):
            raise HTTPException(status_code=400, detail="mode must be 'page' or 'line'")
        if cloud_provider and cloud_provider not in SUPPORTED_CLOUD_PROVIDERS:
            raise HTTPException(
                status_code=400,
                detail=f"cloud_provider must be one of: {', '.join(SUPPORTED_CLOUD_PROVIDERS)}",
            )
        if local_engine not in SUPPORTED_LOCAL_ENGINES:
            raise HTTPException(
                status_code=400,
                detail=f"local_engine must be one of: {', '.join(SUPPORTED_LOCAL_ENGINES)}",
            )
        try:
            if preset != "auto":
                PreprocessConfig.from_preset(preset)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if len(files) > 20:
            raise HTTPException(status_code=400, detail="Batch limit is 20 files per request.")
        items = []
        for f in files:
            try:
                _, bgr, sha = await _read_and_validate_upload(f)
                res = state.pipeline.process_image(
                    bgr,
                    mode=mode,
                    fast=fast,
                    preset=preset,
                    allow_cloud=allow_cloud,
                    is_sensitive=is_sensitive,
                    offline_mode=state.offline_mode,
                    cloud_provider=cloud_provider,
                    local_engine=local_engine,
                )
                items.append({"filename": f.filename, "ok": True, "result": res})
            except HTTPException as exc:
                items.append({"filename": f.filename, "ok": False, "error": exc.detail})
            except BengaliWordOCRReadinessError as exc:
                items.append(
                    {
                        "filename": f.filename,
                        "ok": False,
                        "error": str(exc),
                        "error_type": "engine_not_ready",
                    }
                )
            except Exception as exc:
                items.append({"filename": f.filename, "ok": False, "error": str(exc)})
        return {"count": len(items), "items": items}

    @app.post("/ocr/verify")
    def verify_text(payload: VerifyRequest) -> dict[str, Any]:
        formatted_local = format_ocr_outputs(payload.local_text)
        resp: dict[str, Any] = {
            "local_verbatim": formatted_local["verbatim"],
            "local_normalized": formatted_local["normalized"],
        }
        if payload.cloud_text is not None:
            formatted_cloud = format_ocr_outputs(payload.cloud_text)
            resp["cloud_verbatim"] = formatted_cloud["verbatim"]
            resp["cloud_normalized"] = formatted_cloud["normalized"]
            resp["word_alignment"] = align_words(formatted_local["normalized"], formatted_cloud["normalized"])
        if payload.reference_text is not None:
            resp["metrics_against_reference"] = compute_metrics(payload.reference_text, payload.local_text)
        return resp

    @app.post("/feedback")
    def submit_feedback(payload: FeedbackCreateRequest) -> dict[str, Any]:
        orig_img_path = UPLOAD_CACHE_DIR / f"{payload.image_sha256}.png"
        if not orig_img_path.exists():
            raise HTTPException(status_code=404, detail="Uploaded source image was not found")

        cropped_path = None
        if payload.bbox and len(payload.bbox) == 4:
            img = cv2.imread(str(orig_img_path))
            if img is not None:
                h, w = img.shape[:2]
                x0, y0, x1, y1 = [int(round(v)) for v in payload.bbox]
                x0, y0 = max(0, x0), max(0, y0)
                x1, y1 = min(w, x1), min(h, y1)
                if x1 > x0 and y1 > y0:
                    crop = img[y0:y1, x0:x1]
                    crop_name = f"{payload.image_sha256[:12]}_line{payload.line_index}_{uuid.uuid4().hex[:6]}.png"
                    crop_file = VERIFIED_LINES_DIR / crop_name
                    cv2.imwrite(str(crop_file), crop)
                    cropped_path = str(crop_file.relative_to(PROJECT_ROOT))

        item = state.db.add_feedback(
            image_sha256=payload.image_sha256,
            original_image_path=str(orig_img_path),
            cropped_line_path=cropped_path,
            line_index=payload.line_index,
            bbox=payload.bbox,
            local_prediction=payload.local_prediction,
            cloud_prediction=payload.cloud_prediction,
            cloud_provider=payload.cloud_provider,
            corrected_text=payload.corrected_text,
            source_model=payload.source_model,
            verification_status="pending",
            dataset_license=payload.dataset_license,
            consent_given=False,
            training_eligible=False,
        )
        return {"ok": True, "item": item}

    @app.get("/feedback")
    def list_feedback(
        only_verified: bool = Query(False),
        only_training_eligible: bool = Query(False),
        _auth: None = Depends(require_admin_auth),
    ) -> dict[str, Any]:
        items = state.db.list_feedback(
            only_verified=only_verified,
            only_training_eligible=only_training_eligible,
        )
        return {"count": len(items), "items": items}

    @app.patch("/feedback/{item_id}")
    def update_feedback(
        item_id: str,
        payload: FeedbackUpdateRequest,
        _auth: None = Depends(require_admin_auth),
    ) -> dict[str, Any]:
        updated = state.db.update_feedback(
            item_id,
            corrected_text=payload.corrected_text,
            verification_status=payload.verification_status,
            consent_given=payload.consent_given,
            training_eligible=payload.training_eligible,
            dataset_license=payload.dataset_license,
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Feedback item not found")
        return {"ok": True, "item": updated}

    @app.get("/images/{filename}")
    def get_cached_image(filename: str, _auth: None = Depends(require_admin_auth)) -> FileResponse:
        safe_name = Path(filename).name
        target = UPLOAD_CACHE_DIR / safe_name
        if not target.exists():
            raise HTTPException(status_code=404, detail="Image not found")
        return FileResponse(target, media_type="image/png")

    @app.get("/models")
    def list_models() -> dict[str, Any]:
        return {
            "models": state.db.list_models(),
            "active_orus_weights": str(state.orus.rec_model_path),
        }

    @app.post("/models/activate")
    def activate_model(payload: ModelActivateRequest, _auth: None = Depends(require_admin_auth)) -> dict[str, Any]:
        model = state.db.get_model(payload.model_id)
        if not model:
            raise HTTPException(status_code=404, detail="Model version not found")
        if model["engine"] != "orus":
            raise HTTPException(
                status_code=409,
                detail="Runtime activation is currently supported only for Orus ONNX recognizers.",
            )

        model_path = Path(model["path"])
        if not model_path.is_absolute():
            model_path = PROJECT_ROOT / model_path
        if not model_path.exists() or model_path.suffix.lower() != ".onnx":
            raise HTTPException(status_code=400, detail="Model path must reference an existing ONNX file.")

        candidate = OrusOCREngine(
            weights_dir=state.orus.weights_dir,
            rec_model_path=model_path,
            det_model_path=state.orus.det_model_path,
            threads=getattr(state.orus, "threads", 4),
            model_version=model["version"],
        )
        try:
            candidate.load()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Model failed validation: {exc}") from exc

        previous_engine = state.orus
        previous_active = next(
            (entry for entry in state.db.list_models() if entry["engine"] == "orus" and entry["is_active"]),
            None,
        )
        try:
            state.orus = candidate
            state.pipeline.orus = candidate
            activated = state.db.activate_model(model["id"])
            if not activated:
                raise RuntimeError("Model registry activation failed")
        except Exception:
            state.orus = previous_engine
            state.pipeline.orus = previous_engine
            if previous_active:
                state.db.activate_model(previous_active["id"])
            raise
        return {"ok": True, "active_model": activated}

    @app.get("/metrics")
    def get_metrics() -> dict[str, Any]:
        baseline_rows: list[dict[str, Any]] = []
        csv_path = REPORTS_DIR / "baseline_results.csv"
        if csv_path.exists():
            with open(csv_path, "r", encoding="utf-8") as f:
                baseline_rows = list(csv.DictReader(f))
        return {
            "runtime": state.db.get_metrics_summary(),
            "baseline_benchmarks": baseline_rows,
        }

    @app.get("/api-usage")
    def get_api_usage() -> dict[str, Any]:
        return {
            "offline_mode": state.offline_mode,
            "allow_cloud_default": state.allow_cloud_default,
            "usage": state.usage_store.summary(),
            "limits": {
                "openrouter": {
                    "max_rpm": state.openrouter.max_rpm,
                    "max_rpd": state.openrouter.max_rpd,
                },
            },
            "providers": {
                "openrouter": state.openrouter.health_check(),
            },
        }

    @app.post("/config/offline-mode")
    def set_offline_mode(
        payload: OfflineToggleRequest,
        _auth: None = Depends(require_admin_auth),
    ) -> dict[str, Any]:
        state.offline_mode = payload.offline_mode
        state.pipeline.config.offline_mode = payload.offline_mode
        return {"ok": True, "offline_mode": state.offline_mode}

    @app.get("/datasets")
    def list_datasets() -> dict[str, Any]:
        manifest_path = PROJECT_ROOT / "datasets" / "processed" / "dataset_manifest.json"
        manifests = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        return {
            "datasets": state.db.list_datasets(),
            "manifest_summary": manifests,
            "verified_feedback_count": len(state.db.list_feedback(only_training_eligible=True)),
        }

    @app.get("/training/status")
    def training_status() -> dict[str, Any]:
        jobs = state.db.list_training_jobs()
        for job in jobs:
            jid = job["id"]
            proc = state.training_procs.get(jid)
            if proc is not None:
                rc = proc.poll()
                if rc is not None and job["status"] == "running":
                    status = "completed" if rc == 0 else "failed"
                    state.db.update_training_job(
                        jid,
                        status=status,
                        error_message=None if rc == 0 else f"Process exited with code {rc}",
                        finished=True,
                    )
        return {"jobs": state.db.list_training_jobs()}

    @app.post("/training/start")
    def training_start(
        payload: TrainingStartRequest,
        _auth: None = Depends(require_admin_auth),
    ) -> dict[str, Any]:
        log_dir = PROJECT_ROOT / "runs" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        job = state.db.create_training_job(engine=payload.engine, config=payload.model_dump())
        log_file = log_dir / f"train_{job['id']}.log"

        if payload.dry_run:
            updated = state.db.update_training_job(
                job["id"],
                status="completed",
                metrics={"note": "Dry-run validated training configuration."},
                finished=True,
            )
            return {"ok": True, "job": updated}

        script = (
            PROJECT_ROOT / "training" / "train_orus_smoke.py"
            if payload.engine == "orus"
            else PROJECT_ROOT / "training" / "train_gradet_smoke.py"
        )
        cmd = [
            sys.executable,
            str(script),
            "--steps",
            str(payload.steps),
            "--lr",
            str(payload.lr),
            "--batch-size",
            str(payload.batch_size),
            "--job-id",
            job["id"],
        ]
        log_handle = open(log_file, "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT, text=True, cwd=str(PROJECT_ROOT))
        state.training_procs[job["id"]] = proc
        updated = state.db.update_training_job(job["id"], status="running", pid=proc.pid)
        return {"ok": True, "job": updated}

    @app.post("/training/cancel")
    def training_cancel(
        payload: TrainingCancelRequest,
        _auth: None = Depends(require_admin_auth),
    ) -> dict[str, Any]:
        job = state.db.get_training_job(payload.job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Training job not found")
        proc = state.training_procs.get(payload.job_id)
        if proc is not None and proc.poll() is None:
            proc.terminate()
        updated = state.db.update_training_job(payload.job_id, status="cancelled", finished=True)
        return {"ok": True, "job": updated}

    if FRONTEND_DIST_DIR.exists():
        app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST_DIR / "assets")), name="assets")

        @app.get("/")
        def serve_spa() -> FileResponse:
            return FileResponse(FRONTEND_DIST_DIR / "index.html")

    return app


app = create_app()
