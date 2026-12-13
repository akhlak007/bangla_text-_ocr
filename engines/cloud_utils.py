"""Shared cloud API safety controls: rate limiting, SQLite cache, retries, and privacy guards."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "backend" / "storage" / "bangla_htr.db"


class CloudPolicyError(RuntimeError):
    """Raised when cloud access is blocked by offline mode, privacy policy, or missing key."""


class CloudRateLimitError(RuntimeError):
    """Raised when configured RPM/RPD limits are exceeded."""


class CloudUsageStore:
    """Thread-safe SQLite store for cloud response caching and RPM/RPD usage accounting."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path or os.environ.get("LOCAL_DB_PATH") or DEFAULT_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_tables()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_tables(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cloud_cache (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    image_sha256 TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cloud_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    provider TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    http_status INTEGER,
                    cached INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL,
                    error_code TEXT,
                    counts_toward_quota INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                )
                """
            )
            columns = {row[1] for row in conn.execute("PRAGMA table_info(cloud_usage)")}
            if "counts_toward_quota" not in columns:
                conn.execute(
                    "ALTER TABLE cloud_usage ADD COLUMN counts_toward_quota INTEGER NOT NULL DEFAULT 1"
                )
            conn.commit()

    @staticmethod
    def hash_image(image_bytes: bytes) -> str:
        return hashlib.sha256(image_bytes).hexdigest()

    @staticmethod
    def make_cache_key(provider: str, model_id: str, image_sha256: str) -> str:
        return hashlib.sha256(f"{provider}:{model_id}:{image_sha256}".encode("utf-8")).hexdigest()

    def get_cached(self, cache_key: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT response_json FROM cloud_cache WHERE cache_key = ?", (cache_key,)
            ).fetchone()
            if row is None:
                return None
            return json.loads(row["response_json"])

    def put_cached(
        self, cache_key: str, provider: str, model_id: str, image_sha256: str, payload: dict[str, Any]
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO cloud_cache
                (cache_key, provider, model_id, image_sha256, response_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (cache_key, provider, model_id, image_sha256, json.dumps(payload, ensure_ascii=False), now),
            )
            conn.commit()

    def check_rate_limits(self, provider: str, max_rpm: int, max_rpd: int) -> tuple[bool, str | None]:
        now = datetime.now(timezone.utc)
        minute_ago = datetime.fromtimestamp(now.timestamp() - 60.0, tz=timezone.utc).isoformat()
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        with self._lock, self._connect() as conn:
            rpm = conn.execute(
                """
                SELECT COUNT(*) FROM cloud_usage
                WHERE provider = ? AND cached = 0 AND counts_toward_quota = 1
                  AND status != 'rate_limited' AND created_at >= ?
                """,
                (provider, minute_ago),
            ).fetchone()[0]
            rpd = conn.execute(
                """
                SELECT COUNT(*) FROM cloud_usage
                WHERE provider = ? AND cached = 0 AND counts_toward_quota = 1
                  AND status != 'rate_limited' AND created_at >= ?
                """,
                (provider, day_start),
            ).fetchone()[0]
        if rpm >= max_rpm:
            return False, f"{provider} RPM limit reached ({rpm}/{max_rpm})"
        if rpd >= max_rpd:
            return False, f"{provider} RPD limit reached ({rpd}/{max_rpd})"
        return True, None

    def record_usage(
        self,
        provider: str,
        model_id: str,
        status: str,
        cached: bool = False,
        http_status: int | None = None,
        latency_ms: float | None = None,
        error_code: str | None = None,
        counts_toward_quota: bool = True,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cloud_usage
                (provider, model_id, status, http_status, cached, latency_ms, error_code,
                 counts_toward_quota, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    provider,
                    model_id,
                    status,
                    http_status,
                    int(cached),
                    latency_ms,
                    error_code,
                    int(counts_toward_quota),
                    now,
                ),
            )
            conn.commit()

    def reserve_attempt(
        self, provider: str, model_id: str, max_rpm: int, max_rpd: int, attempt: int
    ) -> None:
        """Atomically enforce quota and reserve one outbound request slot."""
        now = datetime.now(timezone.utc)
        minute_ago = datetime.fromtimestamp(now.timestamp() - 60.0, tz=timezone.utc).isoformat()
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        created_at = now.isoformat()
        with self._lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rpm = conn.execute(
                """SELECT COUNT(*) FROM cloud_usage
                   WHERE provider = ? AND cached = 0 AND counts_toward_quota = 1
                     AND status != 'rate_limited' AND created_at >= ?""",
                (provider, minute_ago),
            ).fetchone()[0]
            rpd = conn.execute(
                """SELECT COUNT(*) FROM cloud_usage
                   WHERE provider = ? AND cached = 0 AND counts_toward_quota = 1
                     AND status != 'rate_limited' AND created_at >= ?""",
                (provider, day_start),
            ).fetchone()[0]
            if rpm >= max_rpm or rpd >= max_rpd:
                conn.rollback()
                limit = f"RPM limit reached ({rpm}/{max_rpm})" if rpm >= max_rpm else f"RPD limit reached ({rpd}/{max_rpd})"
                raise CloudRateLimitError(f"{provider} {limit}")
            conn.execute(
                """INSERT INTO cloud_usage
                   (provider, model_id, status, cached, error_code, counts_toward_quota, created_at)
                   VALUES (?, ?, 'retry_attempt', 0, ?, 1, ?)""",
                (provider, model_id, f"attempt_{attempt + 1}", created_at),
            )
            conn.commit()

    def summary(self) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        minute_ago = datetime.fromtimestamp(now.timestamp() - 60.0, tz=timezone.utc).isoformat()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT provider,
                       SUM(CASE WHEN cached = 0 AND status = 'ok' THEN 1 ELSE 0 END) AS live_ok,
                       SUM(CASE WHEN cached = 1 THEN 1 ELSE 0 END) AS cache_hits,
                       SUM(CASE WHEN cached = 0 AND status NOT IN ('ok', 'rate_limited', 'retry_attempt')
                           THEN 1 ELSE 0 END) AS failures,
                       SUM(CASE WHEN cached = 0 AND counts_toward_quota = 1
                           AND status != 'rate_limited' AND created_at >= ?
                           THEN 1 ELSE 0 END) AS today_calls,
                       SUM(CASE WHEN cached = 0 AND counts_toward_quota = 1
                           AND status != 'rate_limited' AND created_at >= ?
                           THEN 1 ELSE 0 END) AS minute_calls
                FROM cloud_usage
                GROUP BY provider
                """,
                (day_start, minute_ago),
            ).fetchall()
            cache_count = conn.execute("SELECT COUNT(*) FROM cloud_cache").fetchone()[0]
        by_provider = {r["provider"]: dict(r) for r in rows}
        return {"by_provider": by_provider, "cached_entries": cache_count}


def encode_png_bytes(image_bgr: Any) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise ValueError("Failed to encode image as PNG for cloud API")
    return buf.tobytes()


def retry_with_backoff(
    fn: Callable[[], Any],
    max_retries: int = 2,
    base_delay: float = 1.0,
    should_retry: Callable[[Exception], bool] | None = None,
    on_attempt: Callable[[int], None] | None = None,
) -> Any:
    """Bounded exponential backoff retry for transient HTTP 429 / 5xx / timeout errors.

    ``on_attempt`` receives the zero-based attempt index before each call, which lets
    callers account for every outbound request (including retries) in quota stores.
    """
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        if on_attempt is not None:
            on_attempt(attempt)
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries or (should_retry is not None and not should_retry(exc)):
                raise
            delay = min(16.0, base_delay * (2**attempt))
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def make_attempt_recorder(
    store: CloudUsageStore,
    provider: str,
    model_id: str,
    max_rpm: int,
    max_rpd: int,
) -> Callable[[int], None]:
    """Atomically reserve quota immediately before every outbound request attempt."""

    def _record(attempt: int) -> None:
        store.reserve_attempt(provider, model_id, max_rpm, max_rpd, attempt)

    return _record
