"""SQLite persistence layer for feedback, verified dataset samples, model versions, training jobs, and metrics."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "backend" / "storage" / "bangla_htr.db"


class AppDatabase:
    """Thread-safe SQLite repository for the Bangla HTR platform."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path or os.environ.get("LOCAL_DB_PATH") or DEFAULT_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=20)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS feedback_items (
                    id TEXT PRIMARY KEY,
                    image_sha256 TEXT NOT NULL,
                    original_image_path TEXT NOT NULL,
                    cropped_line_path TEXT,
                    line_index INTEGER NOT NULL DEFAULT 0,
                    bbox_json TEXT,
                    local_prediction TEXT NOT NULL,
                    cloud_prediction TEXT,
                    cloud_provider TEXT,
                    corrected_text TEXT NOT NULL,
                    source_model TEXT NOT NULL,
                    verification_status TEXT NOT NULL DEFAULT 'pending',
                    dataset_license TEXT NOT NULL DEFAULT 'user-contributed',
                    consent_given INTEGER NOT NULL DEFAULT 0,
                    training_eligible INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    verified_at TEXT
                );

                CREATE TABLE IF NOT EXISTS model_versions (
                    id TEXT PRIMARY KEY,
                    engine TEXT NOT NULL,
                    version TEXT NOT NULL,
                    path TEXT NOT NULL,
                    base_model TEXT,
                    cer_val REAL,
                    wer_val REAL,
                    cer_test REAL,
                    wer_test REAL,
                    latency_ms REAL,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'registered',
                    notes TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS training_jobs (
                    id TEXT PRIMARY KEY,
                    engine TEXT NOT NULL,
                    status TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    metrics_json TEXT,
                    checkpoint_path TEXT,
                    log_path TEXT,
                    pid INTEGER,
                    error_message TEXT,
                    started_at TEXT NOT NULL,
                    finished_at TEXT
                );

                CREATE TABLE IF NOT EXISTS ocr_requests (
                    id TEXT PRIMARY KEY,
                    image_sha256 TEXT NOT NULL,
                    engine TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    language TEXT,
                    handwritten TEXT,
                    mean_confidence REAL,
                    cloud_used TEXT,
                    needs_review INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS dataset_records (
                    name TEXT PRIMARY KEY,
                    source_url TEXT NOT NULL,
                    license TEXT NOT NULL,
                    commercial_allowed INTEGER NOT NULL DEFAULT 0,
                    training_eligible INTEGER NOT NULL DEFAULT 0,
                    benchmark_only INTEGER NOT NULL DEFAULT 0,
                    sample_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    local_path TEXT,
                    notes TEXT,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.commit()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    # ---------------- Feedback / HITL ----------------
    def add_feedback(
        self,
        *,
        image_sha256: str,
        original_image_path: str,
        cropped_line_path: str | None,
        line_index: int,
        bbox: list[float] | None,
        local_prediction: str,
        cloud_prediction: str | None,
        cloud_provider: str | None,
        corrected_text: str,
        source_model: str,
        verification_status: str = "pending",
        dataset_license: str = "user-contributed",
        consent_given: bool = False,
        training_eligible: bool = False,
    ) -> dict[str, Any]:
        # Guardrail: only explicitly verified AND consented samples are training eligible
        verified = verification_status == "verified"
        eligible = bool(verified and consent_given and training_eligible)
        item_id = str(uuid.uuid4())
        now = self._now()
        verified_at = now if verified else None
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback_items (
                    id, image_sha256, original_image_path, cropped_line_path,
                    line_index, bbox_json, local_prediction, cloud_prediction,
                    cloud_provider, corrected_text, source_model, verification_status,
                    dataset_license, consent_given, training_eligible, created_at, verified_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item_id,
                    image_sha256,
                    original_image_path,
                    cropped_line_path,
                    line_index,
                    json.dumps(bbox) if bbox is not None else None,
                    local_prediction,
                    cloud_prediction,
                    cloud_provider,
                    corrected_text,
                    source_model,
                    verification_status,
                    dataset_license,
                    int(consent_given),
                    int(eligible),
                    now,
                    verified_at,
                ),
            )
            conn.commit()
        return self.get_feedback(item_id)  # type: ignore

    def get_feedback(self, item_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM feedback_items WHERE id = ?", (item_id,)).fetchone()
            return self._row_to_feedback(row) if row else None

    def list_feedback(self, only_verified: bool = False, only_training_eligible: bool = False) -> list[dict[str, Any]]:
        query = "SELECT * FROM feedback_items WHERE 1=1"
        if only_verified:
            query += " AND verification_status = 'verified'"
        if only_training_eligible:
            query += " AND verification_status = 'verified' AND consent_given = 1 AND training_eligible = 1"
        query += " ORDER BY created_at DESC"
        with self._lock, self._connect() as conn:
            rows = conn.execute(query).fetchall()
            return [self._row_to_feedback(r) for r in rows]

    def update_feedback(
        self,
        item_id: str,
        *,
        corrected_text: str | None = None,
        verification_status: str | None = None,
        consent_given: bool | None = None,
        training_eligible: bool | None = None,
        dataset_license: str | None = None,
    ) -> dict[str, Any] | None:
        existing = self.get_feedback(item_id)
        if not existing:
            return None
        new_text = corrected_text if corrected_text is not None else existing["corrected_text"]
        new_status = verification_status if verification_status is not None else existing["verification_status"]
        new_consent = consent_given if consent_given is not None else existing["consent_given"]
        req_eligible = training_eligible if training_eligible is not None else existing["training_eligible"]
        new_lic = dataset_license if dataset_license is not None else existing["dataset_license"]
        final_eligible = bool(new_status == "verified" and new_consent and req_eligible)
        verified_at = self._now() if new_status == "verified" and not existing["verified_at"] else existing["verified_at"]
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE feedback_items
                SET corrected_text = ?, verification_status = ?, consent_given = ?,
                    training_eligible = ?, dataset_license = ?, verified_at = ?
                WHERE id = ?
                """,
                (new_text, new_status, int(new_consent), int(final_eligible), new_lic, verified_at, item_id),
            )
            conn.commit()
        return self.get_feedback(item_id)

    @staticmethod
    def _row_to_feedback(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["bbox"] = json.loads(d.pop("bbox_json")) if d.get("bbox_json") else None
        d["consent_given"] = bool(d["consent_given"])
        d["training_eligible"] = bool(d["training_eligible"])
        return d

    # ---------------- Model Registry ----------------
    def register_model(
        self,
        *,
        engine: str,
        version: str,
        path: str,
        base_model: str | None = None,
        cer_val: float | None = None,
        wer_val: float | None = None,
        cer_test: float | None = None,
        wer_test: float | None = None,
        latency_ms: float | None = None,
        is_active: bool = False,
        status: str = "registered",
        notes: str | None = None,
    ) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM model_versions WHERE engine = ? AND version = ?", (engine, version)
            ).fetchone()
            if existing:
                model_id = existing["id"]
                conn.execute(
                    """
                    UPDATE model_versions
                    SET path = ?, base_model = ?, cer_val = ?, wer_val = ?, cer_test = ?,
                        wer_test = ?, latency_ms = ?, status = ?, notes = ?
                    WHERE id = ?
                    """,
                    (path, base_model, cer_val, wer_val, cer_test, wer_test, latency_ms, status, notes, model_id),
                )
            else:
                model_id = str(uuid.uuid4())
                conn.execute(
                    """
                    INSERT INTO model_versions (
                        id, engine, version, path, base_model, cer_val, wer_val, cer_test,
                        wer_test, latency_ms, is_active, status, notes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        model_id,
                        engine,
                        version,
                        path,
                        base_model,
                        cer_val,
                        wer_val,
                        cer_test,
                        wer_test,
                        latency_ms,
                        int(is_active),
                        status,
                        notes,
                        self._now(),
                    ),
                )
            if is_active:
                conn.execute("UPDATE model_versions SET is_active = 0 WHERE engine = ?", (engine,))
                conn.execute("UPDATE model_versions SET is_active = 1 WHERE id = ?", (model_id,))
            conn.commit()
        return self.get_model(model_id)  # type: ignore

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM model_versions WHERE id = ?", (model_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["is_active"] = bool(d["is_active"])
            return d

    def list_models(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM model_versions ORDER BY created_at DESC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["is_active"] = bool(d["is_active"])
                out.append(d)
            return out

    def activate_model(self, model_id: str) -> dict[str, Any] | None:
        m = self.get_model(model_id)
        if not m:
            return None
        with self._lock, self._connect() as conn:
            conn.execute("UPDATE model_versions SET is_active = 0 WHERE engine = ?", (m["engine"],))
            conn.execute("UPDATE model_versions SET is_active = 1 WHERE id = ?", (model_id,))
            conn.commit()
        return self.get_model(model_id)

    # ---------------- Training Jobs ----------------
    def create_training_job(self, engine: str, config: dict[str, Any], log_path: str | None = None) -> dict[str, Any]:
        job_id = str(uuid.uuid4())
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO training_jobs (id, engine, status, config_json, log_path, started_at)
                VALUES (?, ?, 'queued', ?, ?, ?)
                """,
                (job_id, engine, json.dumps(config), log_path, self._now()),
            )
            conn.commit()
        return self.get_training_job(job_id)  # type: ignore

    def update_training_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        metrics: dict[str, Any] | None = None,
        checkpoint_path: str | None = None,
        pid: int | None = None,
        error_message: str | None = None,
        finished: bool = False,
    ) -> dict[str, Any] | None:
        existing = self.get_training_job(job_id)
        if not existing:
            return None
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE training_jobs
                SET status = ?, metrics_json = ?, checkpoint_path = ?, pid = ?, error_message = ?, finished_at = ?
                WHERE id = ?
                """,
                (
                    status or existing["status"],
                    json.dumps(metrics) if metrics is not None else (
                        json.dumps(existing["metrics"]) if existing["metrics"] is not None else None
                    ),
                    checkpoint_path if checkpoint_path is not None else existing["checkpoint_path"],
                    pid if pid is not None else existing["pid"],
                    error_message if error_message is not None else existing["error_message"],
                    self._now() if finished else existing["finished_at"],
                    job_id,
                ),
            )
            conn.commit()
        return self.get_training_job(job_id)

    def get_training_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM training_jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_job(row) if row else None

    def list_training_jobs(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM training_jobs ORDER BY started_at DESC").fetchall()
            return [self._row_to_job(r) for r in rows]

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["config"] = json.loads(d.pop("config_json"))
        d["metrics"] = json.loads(d.pop("metrics_json")) if d.get("metrics_json") else None
        return d

    # ---------------- OCR Request Metrics ----------------
    def record_ocr_request(
        self,
        *,
        image_sha256: str,
        engine: str,
        mode: str,
        language: str | None,
        handwritten: str | None,
        mean_confidence: float | None,
        cloud_used: str | None,
        needs_review: bool,
        latency_ms: float | None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ocr_requests (
                    id, image_sha256, engine, mode, language, handwritten,
                    mean_confidence, cloud_used, needs_review, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    image_sha256,
                    engine,
                    mode,
                    language,
                    handwritten,
                    mean_confidence,
                    cloud_used,
                    int(needs_review),
                    latency_ms,
                    self._now(),
                ),
            )
            conn.commit()

    def get_metrics_summary(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS total_requests,
                       AVG(mean_confidence) AS avg_confidence,
                       AVG(latency_ms) AS avg_latency_ms,
                       SUM(CASE WHEN cloud_used IS NOT NULL AND cloud_used != '' THEN 1 ELSE 0 END) AS cloud_fallback_count,
                       SUM(needs_review) AS review_flagged_count
                FROM ocr_requests
                """
            ).fetchone()
            fb = conn.execute(
                """
                SELECT COUNT(*) AS total_feedback,
                       SUM(CASE WHEN verification_status = 'verified' THEN 1 ELSE 0 END) AS verified_count,
                       SUM(CASE WHEN verification_status = 'verified' AND consent_given = 1 AND training_eligible = 1 THEN 1 ELSE 0 END) AS training_eligible_count
                FROM feedback_items
                """
            ).fetchone()
        return {
            "ocr": dict(row) if row else {},
            "feedback": dict(fb) if fb else {},
        }

    # ---------------- Dataset Registry ----------------
    def upsert_dataset(
        self,
        *,
        name: str,
        source_url: str,
        license: str,
        commercial_allowed: bool,
        training_eligible: bool,
        benchmark_only: bool,
        sample_count: int,
        status: str,
        local_path: str | None = None,
        notes: str | None = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO dataset_records (
                    name, source_url, license, commercial_allowed, training_eligible,
                    benchmark_only, sample_count, status, local_path, notes, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name,
                    source_url,
                    license,
                    int(commercial_allowed),
                    int(training_eligible),
                    int(benchmark_only),
                    sample_count,
                    status,
                    local_path,
                    notes,
                    self._now(),
                ),
            )
            conn.commit()

    def list_datasets(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM dataset_records ORDER BY name ASC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["commercial_allowed"] = bool(d["commercial_allowed"])
                d["training_eligible"] = bool(d["training_eligible"])
                d["benchmark_only"] = bool(d["benchmark_only"])
                out.append(d)
            return out
