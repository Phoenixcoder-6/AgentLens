"""
storage/db.py — SQLite Database Manager
=========================================
Day 8: Creates and manages the AgentLens SQLite database.

Four tables:
    runs     — one row per pipeline run (+ full JSON blob)
    steps    — one row per agent step within a run
    analysis — one row per analyzer result (populated by future analyzers)
    metrics  — one row per named metric per step (latency, tokens, etc.)

Design decisions:
    - JSON blobs for full trace payloads (human-readable, portable)
    - Foreign keys enforced for data integrity
    - Upsert (INSERT OR REPLACE) so re-running a pipeline is idempotent
    - Single file DB at data/agentlens.db (configurable via DB_PATH)
"""

from __future__ import annotations

import json
import os
import queue
import random
import sqlite3
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

# ─────────────────────────────────────────────────────────────────────────────
# Default DB path
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_DB_PATH = "data/agentlens.db"


# ─────────────────────────────────────────────────────────────────────────────
# DDL — Table definitions
# ─────────────────────────────────────────────────────────────────────────────

_CREATE_RUNS = """
CREATE TABLE IF NOT EXISTS runs (
    run_id           TEXT PRIMARY KEY,
    workflow         TEXT NOT NULL,
    timestamp        TEXT NOT NULL,
    status           TEXT NOT NULL,
    total_latency_ms REAL DEFAULT 0.0,
    total_tokens     INTEGER DEFAULT 0,
    schema_version   TEXT NOT NULL,
    trace_path       TEXT,
    trace_json       TEXT,
    expected_output  TEXT,
    tenant_id        TEXT NOT NULL DEFAULT 'default',
    org_id           TEXT NOT NULL DEFAULT 'default'
);
"""

_CREATE_STEPS = """
CREATE TABLE IF NOT EXISTS steps (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id             TEXT NOT NULL,
    step               INTEGER NOT NULL,
    agent              TEXT NOT NULL,
    status             TEXT NOT NULL,
    latency_ms         REAL DEFAULT 0.0,
    tokens_prompt      INTEGER DEFAULT 0,
    tokens_completion  INTEGER DEFAULT 0,
    tokens_total       INTEGER DEFAULT 0,
    diff_summary       TEXT DEFAULT '',
    error              TEXT,
    timestamp          TEXT NOT NULL,
    schema_version     TEXT NOT NULL,
    tenant_id          TEXT NOT NULL DEFAULT 'default',
    org_id             TEXT NOT NULL DEFAULT 'default',
    FOREIGN KEY (run_id) REFERENCES runs(run_id),
    UNIQUE (run_id, step)
);
"""

_CREATE_ANALYSIS = """
CREATE TABLE IF NOT EXISTS analysis (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id         TEXT NOT NULL,
    step           INTEGER,
    analyzer       TEXT NOT NULL,
    category       TEXT,
    verdict        TEXT,
    confidence     REAL DEFAULT 0.0,
    details_json   TEXT,
    timestamp      TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    tenant_id      TEXT NOT NULL DEFAULT 'default',
    org_id         TEXT NOT NULL DEFAULT 'default',
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);
"""

_CREATE_METRICS = """
CREATE TABLE IF NOT EXISTS metrics (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id         TEXT NOT NULL,
    step           INTEGER,
    agent          TEXT,
    metric_name    TEXT NOT NULL,
    metric_value   REAL,
    metric_unit    TEXT DEFAULT '',
    timestamp      TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    tenant_id      TEXT NOT NULL DEFAULT 'default',
    org_id         TEXT NOT NULL DEFAULT 'default'
);
"""

_CREATE_LLM_CACHE = """
CREATE TABLE IF NOT EXISTS llm_cache (
    cache_key     TEXT PRIMARY KEY,
    prompt        TEXT NOT NULL,
    model         TEXT NOT NULL,
    response_text TEXT NOT NULL,
    token_cost    INTEGER DEFAULT 0,
    created_at    TEXT NOT NULL,
    expires_at    TEXT NOT NULL
);
"""

_CREATE_RULE_MATCHES = """
CREATE TABLE IF NOT EXISTS rule_matches (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       TEXT NOT NULL,
    rule_id      TEXT NOT NULL,
    rule_version TEXT NOT NULL DEFAULT '1.0.0',
    category     TEXT,
    severity     TEXT,
    agent        TEXT,
    step         INTEGER,
    description  TEXT,
    matched_at   TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);
"""

_CREATE_RULE_MATCHES_IDX = [
    "CREATE INDEX IF NOT EXISTS idx_rule_matches_rule_id ON rule_matches(rule_id);",
    "CREATE INDEX IF NOT EXISTS idx_rule_matches_run_id ON rule_matches(run_id);",
]

_CREATE_SECONDARY_INDICES = [
    "CREATE INDEX IF NOT EXISTS idx_analysis_run_step ON analysis(run_id, step);",
    "CREATE INDEX IF NOT EXISTS idx_analysis_run_id ON analysis(run_id);",
    "CREATE INDEX IF NOT EXISTS idx_metrics_run_step ON metrics(run_id, step);",
    "CREATE INDEX IF NOT EXISTS idx_metrics_run_name ON metrics(run_id, metric_name);",
    "CREATE INDEX IF NOT EXISTS idx_runs_timestamp ON runs(timestamp DESC);",
    "CREATE INDEX IF NOT EXISTS idx_steps_run_status ON steps(run_id, status);",
]

_CREATE_TENANT_INDICES = [
    "CREATE INDEX IF NOT EXISTS idx_runs_tenant_timestamp ON runs(tenant_id, timestamp DESC);",
    "CREATE INDEX IF NOT EXISTS idx_runs_tenant_run_id ON runs(tenant_id, run_id);",
    "CREATE INDEX IF NOT EXISTS idx_steps_tenant_run_id ON steps(tenant_id, run_id);",
    "CREATE INDEX IF NOT EXISTS idx_analysis_tenant_run_id ON analysis(tenant_id, run_id);",
    "CREATE INDEX IF NOT EXISTS idx_metrics_tenant_run_id ON metrics(tenant_id, run_id);",
]

_CREATE_API_KEYS = """
CREATE TABLE IF NOT EXISTS api_keys (
    key_id       TEXT PRIMARY KEY,
    key_prefix   TEXT NOT NULL,
    key_hash     TEXT NOT NULL UNIQUE,
    name         TEXT NOT NULL,
    user_id      TEXT NOT NULL,
    tenant_id    TEXT NOT NULL DEFAULT 'default',
    org_id       TEXT NOT NULL DEFAULT 'default',
    scopes_json  TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    expires_at   TEXT,
    revoked_at   TEXT,
    last_used_at TEXT
);
"""

_CREATE_ANALYSIS_JOBS = """
CREATE TABLE IF NOT EXISTS analysis_jobs (
    job_id       TEXT PRIMARY KEY,
    run_id       TEXT NOT NULL,
    tenant_id    TEXT NOT NULL DEFAULT 'default',
    status       TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);
"""

_CREATE_RATE_LIMIT_BUCKETS = """
CREATE TABLE IF NOT EXISTS rate_limit_buckets (
    bucket_key   TEXT PRIMARY KEY,
    count        INTEGER NOT NULL DEFAULT 0,
    reset_at     REAL NOT NULL
);
"""

_CREATE_OTLP_SPAN_BUFFER = """
CREATE TABLE IF NOT EXISTS otlp_span_buffer (
    buffer_key          TEXT PRIMARY KEY,
    tenant_id           TEXT NOT NULL DEFAULT 'default',
    org_id              TEXT NOT NULL DEFAULT 'default',
    trace_id            TEXT NOT NULL,
    raw_spans_json      TEXT NOT NULL,
    resource_attrs_json TEXT NOT NULL,
    first_seen_ts       REAL NOT NULL,
    last_updated_ts     REAL NOT NULL,
    batch_count         INTEGER NOT NULL DEFAULT 1
);
"""

_CREATE_TIER2_INDICES = [
    "CREATE INDEX IF NOT EXISTS idx_api_keys_hash ON api_keys(key_hash);",
    "CREATE INDEX IF NOT EXISTS idx_api_keys_tenant ON api_keys(tenant_id, revoked_at);",
    "CREATE INDEX IF NOT EXISTS idx_analysis_jobs_tenant_created ON analysis_jobs(tenant_id, created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_analysis_jobs_run_id ON analysis_jobs(run_id);",
    "CREATE INDEX IF NOT EXISTS idx_rate_limit_reset ON rate_limit_buckets(reset_at);",
    "CREATE INDEX IF NOT EXISTS idx_otlp_buffer_updated ON otlp_span_buffer(last_updated_ts);",
    "CREATE INDEX IF NOT EXISTS idx_otlp_buffer_tenant ON otlp_span_buffer(tenant_id, trace_id);",
]

_ALL_DDL = [
    _CREATE_RUNS,
    _CREATE_STEPS,
    _CREATE_ANALYSIS,
    _CREATE_METRICS,
    _CREATE_LLM_CACHE,
    _CREATE_RULE_MATCHES,
    _CREATE_API_KEYS,
    _CREATE_ANALYSIS_JOBS,
    _CREATE_RATE_LIMIT_BUCKETS,
    _CREATE_OTLP_SPAN_BUFFER,
    *_CREATE_RULE_MATCHES_IDX,
    *_CREATE_SECONDARY_INDICES,
    *_CREATE_TIER2_INDICES,
]


# ─────────────────────────────────────────────────────────────────────────────
# SQLite Connection Pool & Concurrency Management (Day 49)
# ─────────────────────────────────────────────────────────────────────────────


class SQLiteConnectionPool:
    """
    Thread-safe connection pool for SQLite with WAL mode, busy timeout,
    and synchronous PRAGMA settings.
    """

    def __init__(
        self,
        db_path: str,
        max_connections: int = 10,
        timeout: float = 10.0,
    ) -> None:
        self.db_path = db_path
        # In-memory SQLite databases cannot be shared across distinct connection handles
        # unless using shared-cache URI mode. For :memory:, cap at 1 connection to prevent split DBs.
        is_memory = db_path == ":memory:" or "mode=memory" in db_path
        self.max_connections = 1 if is_memory else max(1, max_connections)
        self.timeout = timeout
        self._pool: queue.Queue[sqlite3.Connection] = queue.Queue(maxsize=self.max_connections)
        self._lock = threading.RLock()
        self._all_connections: set[sqlite3.Connection] = set()
        self._closed = False

    def _create_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.db_path,
            timeout=self.timeout,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        # Pragmas for high concurrency & durability (Day 49)
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(f"PRAGMA busy_timeout = {int(self.timeout * 1000)};")
        conn.execute("PRAGMA synchronous = NORMAL;")
        if self.db_path != ":memory:" and not self.db_path.startswith("file::memory:"):
            try:
                conn.execute("PRAGMA journal_mode = WAL;")
            except Exception:
                pass
        return conn

    def acquire(self) -> sqlite3.Connection:
        with self._lock:
            if self._closed:
                raise RuntimeError("Connection pool is closed")
            while not self._pool.empty():
                try:
                    conn = self._pool.get_nowait()
                except queue.Empty:
                    break

                try:
                    conn.execute("SELECT 1;")
                    return conn
                except (sqlite3.ProgrammingError, sqlite3.OperationalError):
                    if conn in self._all_connections:
                        self._all_connections.discard(conn)
                    try:
                        conn.close()
                    except Exception:
                        pass
                    continue

            if len(self._all_connections) < self.max_connections:
                conn = self._create_connection()
                self._all_connections.add(conn)
                return conn

        deadline = time.time() + self.timeout
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise sqlite3.OperationalError(
                    f"Timed out after {self.timeout}s waiting for a pooled SQLite connection"
                )
            try:
                conn = self._pool.get(timeout=max(0.001, remaining))
            except queue.Empty:
                raise sqlite3.OperationalError(
                    f"Timed out after {self.timeout}s waiting for a pooled SQLite connection"
                ) from None

            try:
                conn.execute("SELECT 1;")
                return conn
            except (sqlite3.ProgrammingError, sqlite3.OperationalError):
                with self._lock:
                    if conn in self._all_connections:
                        self._all_connections.discard(conn)
                try:
                    conn.close()
                except Exception:
                    pass
                with self._lock:
                    if len(self._all_connections) < self.max_connections:
                        new_conn = self._create_connection()
                        self._all_connections.add(new_conn)
                        return new_conn
                continue

    def release(self, conn: sqlite3.Connection, discard: bool = False) -> None:
        with self._lock:
            if self._closed or discard:
                try:
                    conn.close()
                except Exception:
                    pass
                self._all_connections.discard(conn)
                return

            try:
                self._pool.put_nowait(conn)
            except queue.Full:
                try:
                    conn.close()
                except Exception:
                    pass
                self._all_connections.discard(conn)

    def close_all(self) -> None:
        with self._lock:
            self._closed = True
            while not self._pool.empty():
                try:
                    conn = self._pool.get_nowait()
                    conn.close()
                except Exception:
                    pass
            for conn in list(self._all_connections):
                try:
                    conn.close()
                except Exception:
                    pass
            self._all_connections.clear()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "max_connections": self.max_connections,
                "active_connections": len(self._all_connections),
                "available": self._pool.qsize(),
            }


# ─────────────────────────────────────────────────────────────────────────────
# DatabaseManager
# ─────────────────────────────────────────────────────────────────────────────


class DatabaseManager:
    """
    Manages the SQLite connection pool and all CRUD operations.

    Usage:
        db = DatabaseManager()           # uses default path
        db = DatabaseManager("custom.db")

        with db.connection() as conn:    # context manager for pooled connections
            ...

        db.initialize()                  # create tables if not exist
    """

    def __init__(
        self,
        db_path: str | os.PathLike[str] | None = None,
        pool_size: int | None = None,
    ) -> None:
        if db_path is not None:
            resolved_path = os.fspath(db_path)
        elif DEFAULT_DB_PATH != "data/agentlens.db":
            resolved_path = DEFAULT_DB_PATH
        elif os.getenv("DB_PATH"):
            resolved_path = str(os.getenv("DB_PATH"))
        else:
            try:
                from config.config_loader import get

                resolved_path = str(get("storage", "db_path", DEFAULT_DB_PATH) or DEFAULT_DB_PATH)
            except Exception:
                resolved_path = DEFAULT_DB_PATH
        self.db_path = resolved_path
        os.makedirs(
            os.path.dirname(self.db_path) if os.path.dirname(self.db_path) else ".",
            exist_ok=True,
        )

        resolved_pool_size = pool_size
        if resolved_pool_size is None:
            try:
                from config.config_loader import get

                resolved_pool_size = int(get("storage", "pool_size", 10) or 10)
            except Exception:
                resolved_pool_size = 10

        self.pool = SQLiteConnectionPool(
            self.db_path,
            max_connections=resolved_pool_size,
            timeout=10.0,
        )

    @contextmanager
    def connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Context manager that yields a pooled connection and commits/rolls back."""
        conn = self.pool.acquire()
        discard = False
        try:
            yield conn
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:
                discard = True
            raise
        finally:
            self.pool.release(conn, discard=discard)

    def close(self) -> None:
        """Close all connections in the pool."""
        self.pool.close_all()

    def get_adapter(self) -> Any:
        """Return a SQLiteStorageAdapter wrapping this DatabaseManager instance."""
        from storage.sqlite_adapter import SQLiteStorageAdapter

        return SQLiteStorageAdapter(db=self)

    def execute_with_retry(
        self,
        func: Callable[[sqlite3.Connection], Any],
        max_retries: int = 5,
        base_delay: float = 0.05,
    ) -> Any:
        """
        Execute a database transaction with exponential backoff on database lock contention.
        """
        attempt = 0
        while True:
            try:
                with self.connection() as conn:
                    return func(conn)
            except sqlite3.OperationalError as exc:
                if "locked" in str(exc).lower() or "busy" in str(exc).lower():
                    attempt += 1
                    if attempt >= max_retries:
                        raise
                    delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0.005, 0.02)
                    time.sleep(delay)
                else:
                    raise

    def get_pragmas(self) -> dict[str, Any]:
        """Return active SQLite PRAGMA configuration values."""
        with self.connection() as conn:
            journal = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            sync = conn.execute("PRAGMA synchronous;").fetchone()[0]
            busy = conn.execute("PRAGMA busy_timeout;").fetchone()[0]
            fk = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
            return {
                "journal_mode": str(journal).lower(),
                "synchronous": sync,
                "busy_timeout": busy,
                "foreign_keys": fk,
            }

    def _migrate_tenant_columns(self, conn: sqlite3.Connection) -> None:
        """Add tenant_id and org_id to existing SQLite tables if not present (Day 71 Multi-Tenancy)."""
        tables = ("runs", "steps", "analysis", "metrics")
        for table in tables:
            try:
                cursor = conn.execute(f"PRAGMA table_info({table});")
                existing_cols = {row[1] for row in cursor.fetchall()}
                if "tenant_id" not in existing_cols:
                    conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN tenant_id TEXT NOT NULL DEFAULT 'default'"
                    )
                if "org_id" not in existing_cols:
                    conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN org_id TEXT NOT NULL DEFAULT 'default'"
                    )
            except sqlite3.OperationalError:
                pass

    def initialize(self) -> None:
        """Create all tables and indices if they do not already exist."""
        with self.connection() as conn:
            for ddl in _ALL_DDL:
                conn.execute(ddl)

            # Migration: add expected_output if missing
            try:
                conn.execute("ALTER TABLE runs ADD COLUMN expected_output TEXT")
            except sqlite3.OperationalError:
                pass  # Column already exists

            # Multi-tenant migration: add tenant_id and org_id to existing tables
            self._migrate_tenant_columns(conn)

            # Create compound tenant indices after columns are guaranteed to exist
            for tenant_idx_ddl in _CREATE_TENANT_INDICES:
                try:
                    conn.execute(tenant_idx_ddl)
                except sqlite3.OperationalError:
                    pass

            # Run ANALYZE for cost-based query planner statistics (Day 68)
            try:
                conn.execute("ANALYZE;")
            except sqlite3.OperationalError:
                pass

    # ── Runs ──────────────────────────────────────────────────────────────────

    def insert_run(
        self,
        run_id: str,
        workflow: str,
        timestamp: str,
        status: str,
        total_latency_ms: float,
        total_tokens: int,
        schema_version: str,
        trace_path: str | None = None,
        trace_json: str | None = None,
        expected_output: str | None = None,
        conn: sqlite3.Connection | None = None,
        tenant_id: str = "default",
        org_id: str = "default",
    ) -> None:
        """Insert or replace a run record."""

        def _exec(c: sqlite3.Connection) -> None:
            c.execute(
                """
                INSERT OR REPLACE INTO runs
                    (run_id, workflow, timestamp, status,
                     total_latency_ms, total_tokens, schema_version,
                     trace_path, trace_json, expected_output,
                     tenant_id, org_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    workflow,
                    timestamp,
                    status,
                    total_latency_ms,
                    total_tokens,
                    schema_version,
                    trace_path,
                    trace_json,
                    expected_output,
                    tenant_id,
                    org_id,
                ),
            )

        if conn is not None:
            _exec(conn)
        else:
            with self.connection() as c:
                _exec(c)

    def get_run(
        self,
        run_id: str,
        tenant_id: str | None = None,
        hydrate_blobs: bool = False,
        blob_store: Any = None,
    ) -> dict[str, Any] | None:
        """
        Fetch a run row by run_id, optionally scoped by tenant_id. Returns None if not found.
        When `hydrate_blobs=True`, transparently resolves any `blob://...` references in `trace_json`.
        """
        with self.connection() as conn:
            if tenant_id is not None:
                row = conn.execute(
                    "SELECT * FROM runs WHERE run_id = ? AND tenant_id = ?",
                    (run_id, tenant_id),
                ).fetchone()
            else:
                row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if not row:
            return None
        result = dict(row)
        if hydrate_blobs and result.get("trace_json"):
            from storage.blob_store import hydrate_trace_json

            result["trace_json"] = hydrate_trace_json(
                str(result["trace_json"]),
                blob_store=blob_store,
            )
        return result

    def list_runs(
        self,
        limit: int = 50,
        status_filter: str | None = None,
        workflow_filter: str | None = None,
        tenant_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """List run summaries, newest first, optionally scoped by tenant_id."""
        query = "SELECT run_id, workflow, timestamp, status, total_latency_ms, total_tokens, tenant_id, org_id FROM runs"
        params: list[Any] = []
        filters = []
        if tenant_id is not None:
            filters.append("tenant_id = ?")
            params.append(tenant_id)
        if status_filter:
            filters.append("status = ?")
            params.append(status_filter)
        if workflow_filter:
            filters.append("workflow = ?")
            params.append(workflow_filter)
        if filters:
            query += " WHERE " + " AND ".join(filters)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)

        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    # ── Steps ─────────────────────────────────────────────────────────────────

    def insert_step(
        self,
        run_id: str,
        step: int,
        agent: str,
        status: str,
        latency_ms: float,
        tokens_prompt: int,
        tokens_completion: int,
        tokens_total: int,
        diff_summary: str,
        timestamp: str,
        schema_version: str,
        error: str | None = None,
        conn: sqlite3.Connection | None = None,
        tenant_id: str = "default",
        org_id: str = "default",
    ) -> None:
        """Insert or replace a step record."""

        def _exec(c: sqlite3.Connection) -> None:
            c.execute(
                """
                INSERT OR REPLACE INTO steps
                    (run_id, step, agent, status, latency_ms,
                     tokens_prompt, tokens_completion, tokens_total,
                     diff_summary, error, timestamp, schema_version,
                     tenant_id, org_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    step,
                    agent,
                    status,
                    latency_ms,
                    tokens_prompt,
                    tokens_completion,
                    tokens_total,
                    diff_summary,
                    error,
                    timestamp,
                    schema_version,
                    tenant_id,
                    org_id,
                ),
            )

        if conn is not None:
            _exec(conn)
        else:
            with self.connection() as c:
                _exec(c)

    def get_steps_for_run(
        self,
        run_id: str,
        tenant_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch all steps for a run, ordered by step number, optionally scoped by tenant_id."""
        with self.connection() as conn:
            if tenant_id is not None:
                rows = conn.execute(
                    "SELECT * FROM steps WHERE run_id = ? AND tenant_id = ? ORDER BY step ASC",
                    (run_id, tenant_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM steps WHERE run_id = ? ORDER BY step ASC",
                    (run_id,),
                ).fetchall()
        return [dict(r) for r in rows]

    # ── Analysis ──────────────────────────────────────────────────────────────

    def insert_analysis(
        self,
        run_id: str,
        analyzer: str,
        timestamp: str,
        schema_version: str,
        step: int | None = None,
        category: str | None = None,
        verdict: str | None = None,
        confidence: float = 0.0,
        details: dict | None = None,
        conn: sqlite3.Connection | None = None,
        tenant_id: str = "default",
        org_id: str = "default",
    ) -> None:
        """Insert an analysis result row."""

        def _exec(c: sqlite3.Connection) -> None:
            c.execute(
                """
                INSERT INTO analysis
                    (run_id, step, analyzer, category, verdict,
                     confidence, details_json, timestamp, schema_version,
                     tenant_id, org_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    step,
                    analyzer,
                    category,
                    verdict,
                    confidence,
                    json.dumps(details or {}),
                    timestamp,
                    schema_version,
                    tenant_id,
                    org_id,
                ),
            )

        if conn is not None:
            _exec(conn)
        else:
            with self.connection() as c:
                _exec(c)

    def get_analysis_for_run(
        self,
        run_id: str,
        analyzer: str | None = None,
        tenant_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch all analysis records for a run, optionally filtered by analyzer and tenant_id."""
        query = "SELECT * FROM analysis WHERE run_id = ?"
        params: list[Any] = [run_id]
        if tenant_id is not None:
            query += " AND tenant_id = ?"
            params.append(tenant_id)
        if analyzer:
            query += " AND analyzer = ?"
            params.append(analyzer)
        query += " ORDER BY id ASC"

        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def save_blast_radius(
        self,
        report: Any,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        """
        Persist a BlastRadiusReport into the analysis table and individual metrics into metrics table.
        """
        report_dict = report.model_dump() if hasattr(report, "model_dump") else dict(report)
        run_id = report_dict.get("run_id", "")
        ts = report_dict.get("timestamp", datetime.now(UTC).isoformat())
        if hasattr(ts, "isoformat"):
            ts = ts.isoformat()
        schema_ver = report_dict.get("schema_version", "1.0")
        t_id = report_dict.get("tenant_id", "default") or "default"
        o_id = report_dict.get("org_id", "default") or "default"

        self.insert_analysis(
            run_id=run_id,
            analyzer="blast_radius",
            category="causal",
            verdict="calculated",
            confidence=1.0,
            details=report_dict,
            timestamp=str(ts),
            schema_version=schema_ver,
            conn=conn,
            tenant_id=t_id,
            org_id=o_id,
        )

        wasted_tokens = report_dict.get("wasted_tokens", {})
        total_tokens = (
            wasted_tokens.get("total", 0)
            if isinstance(wasted_tokens, dict)
            else getattr(wasted_tokens, "total", 0)
        )
        cost_usd = float(report_dict.get("wasted_cost_usd", 0.0))
        latency_ms = float(report_dict.get("wasted_latency_ms", 0.0))
        ratio = float(report_dict.get("tainted_steps_ratio", 0.0))

        self.insert_metric(
            run_id,
            "wasted_cost_usd",
            cost_usd,
            str(ts),
            schema_ver,
            metric_unit="USD",
            conn=conn,
            tenant_id=t_id,
            org_id=o_id,
        )
        self.insert_metric(
            run_id,
            "wasted_tokens_total",
            float(total_tokens),
            str(ts),
            schema_ver,
            metric_unit="tokens",
            conn=conn,
            tenant_id=t_id,
            org_id=o_id,
        )
        self.insert_metric(
            run_id,
            "wasted_latency_ms",
            latency_ms,
            str(ts),
            schema_ver,
            metric_unit="ms",
            conn=conn,
            tenant_id=t_id,
            org_id=o_id,
        )
        self.insert_metric(
            run_id,
            "tainted_steps_ratio",
            ratio,
            str(ts),
            schema_ver,
            metric_unit="ratio",
            conn=conn,
            tenant_id=t_id,
            org_id=o_id,
        )

    def get_blast_radius(self, run_id: str, tenant_id: str | None = None) -> dict[str, Any] | None:
        """Fetch the most recent blast radius analysis record for a run, optionally scoped by tenant_id."""
        with self.connection() as conn:
            if tenant_id is not None:
                row = conn.execute(
                    "SELECT details_json FROM analysis WHERE run_id = ? AND tenant_id = ? AND analyzer = 'blast_radius' ORDER BY id DESC LIMIT 1",
                    (run_id, tenant_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT details_json FROM analysis WHERE run_id = ? AND analyzer = 'blast_radius' ORDER BY id DESC LIMIT 1",
                    (run_id,),
                ).fetchone()
        if not row or not row["details_json"]:
            return None
        try:
            return json.loads(row["details_json"])
        except Exception:
            return None

    def save_remediation_patch(
        self,
        patch: Any,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        """
        Persist a RemediationPatch into the analysis table (Day 64).
        """
        patch_dict = patch.model_dump() if hasattr(patch, "model_dump") else dict(patch)
        run_id = patch_dict.get("run_id", "")
        ts = patch_dict.get("timestamp", datetime.now(UTC).isoformat())
        if hasattr(ts, "isoformat"):
            ts = ts.isoformat()
        schema_ver = patch_dict.get("schema_version", "1.0")
        conf = float(patch_dict.get("confidence", 0.9))
        t_id = patch_dict.get("tenant_id", "default") or "default"
        o_id = patch_dict.get("org_id", "default") or "default"

        self.insert_analysis(
            run_id=run_id,
            analyzer="prompt_fixer",
            category="remediation",
            verdict="patch_generated",
            confidence=conf,
            details=patch_dict,
            timestamp=str(ts),
            schema_version=schema_ver,
            conn=conn,
            tenant_id=t_id,
            org_id=o_id,
        )

    def get_remediation_patch(
        self,
        run_id: str,
        tenant_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Fetch the most recent prompt remediation patch record for a run, optionally scoped by tenant_id."""
        with self.connection() as conn:
            if tenant_id is not None:
                row = conn.execute(
                    "SELECT details_json FROM analysis WHERE run_id = ? AND tenant_id = ? AND analyzer = 'prompt_fixer' ORDER BY id DESC LIMIT 1",
                    (run_id, tenant_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT details_json FROM analysis WHERE run_id = ? AND analyzer = 'prompt_fixer' ORDER BY id DESC LIMIT 1",
                    (run_id,),
                ).fetchone()
        if not row or not row["details_json"]:
            return None
        try:
            return json.loads(row["details_json"])
        except Exception:
            return None

    # ── Metrics ───────────────────────────────────────────────────────────────

    def insert_metric(
        self,
        run_id: str,
        metric_name: str,
        metric_value: float,
        timestamp: str,
        schema_version: str,
        step: int | None = None,
        agent: str | None = None,
        metric_unit: str = "",
        conn: sqlite3.Connection | None = None,
        tenant_id: str = "default",
        org_id: str = "default",
    ) -> None:
        """Insert a named metric row."""

        def _exec(c: sqlite3.Connection) -> None:
            c.execute(
                """
                INSERT INTO metrics
                    (run_id, step, agent, metric_name, metric_value,
                     metric_unit, timestamp, schema_version,
                     tenant_id, org_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    step,
                    agent,
                    metric_name,
                    metric_value,
                    metric_unit,
                    timestamp,
                    schema_version,
                    tenant_id,
                    org_id,
                ),
            )

        if conn is not None:
            _exec(conn)
        else:
            with self.connection() as c:
                _exec(c)

    def get_metrics_for_run(
        self,
        run_id: str,
        tenant_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch all metrics for a run, optionally scoped by tenant_id."""
        with self.connection() as conn:
            if tenant_id is not None:
                rows = conn.execute(
                    "SELECT * FROM metrics WHERE run_id = ? AND tenant_id = ? ORDER BY step ASC, metric_name ASC",
                    (run_id, tenant_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM metrics WHERE run_id = ? ORDER BY step ASC, metric_name ASC",
                    (run_id,),
                ).fetchall()
        return [dict(r) for r in rows]

    # -- LLM Cache -------------------------------------------------------------

    def get_cached_llm_response(self, cache_key: str, now_iso: str) -> tuple[str, int] | None:
        """Fetch unexpired cached response for key. Returns (response_text, token_cost) or None."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT response_text, token_cost FROM llm_cache WHERE cache_key = ? AND expires_at > ?",
                (cache_key, now_iso),
            ).fetchone()
        if row:
            return str(row["response_text"]), int(row["token_cost"])
        return None

    def set_cached_llm_response(
        self,
        cache_key: str,
        prompt: str,
        model: str,
        response_text: str,
        token_cost: int,
        created_at: str,
        expires_at: str,
    ) -> None:
        """Insert or replace an LLM response cache entry."""
        with self.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache
                    (cache_key, prompt, model, response_text, token_cost, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    prompt,
                    model,
                    response_text,
                    token_cost,
                    created_at,
                    expires_at,
                ),
            )

    def purge_expired_llm_cache(self, now_iso: str) -> int:
        """Remove expired cache records and return the count of deleted rows."""
        with self.connection() as conn:
            cursor = conn.execute("DELETE FROM llm_cache WHERE expires_at <= ?", (now_iso,))
            return cursor.rowcount

    # -- Rule matches (Day 32) -------------------------------------------------

    def insert_rule_matches(
        self,
        run_id: str,
        matches: list[Any],
        conn: sqlite3.Connection | None = None,
    ) -> int:
        """
        Replace all stored rule matches for a run (idempotent on re-analysis).

        ``matches`` may be RuleMatch objects or dicts. Returns rows inserted.
        """
        import datetime

        now = datetime.datetime.now(datetime.UTC).isoformat()

        def _val(m: Any, key: str, default: Any = None) -> Any:
            v = m.get(key, default) if isinstance(m, dict) else getattr(m, key, default)
            return getattr(v, "value", v)  # unwrap enums

        def _exec(c: sqlite3.Connection) -> None:
            c.execute("DELETE FROM rule_matches WHERE run_id = ?", (run_id,))
            for m in matches:
                c.execute(
                    """
                    INSERT INTO rule_matches
                        (run_id, rule_id, rule_version, category, severity,
                         agent, step, description, matched_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        str(_val(m, "rule_id", "unknown")),
                        str(_val(m, "rule_version", "1.0.0")),
                        _val(m, "category"),
                        _val(m, "severity"),
                        _val(m, "agent"),
                        _val(m, "step"),
                        _val(m, "description"),
                        now,
                    ),
                )

        if conn is not None:
            _exec(conn)
        else:
            with self.connection() as c:
                _exec(c)

        return len(matches)

    def get_rule_stats(self) -> list[dict[str, Any]]:
        """
        Per-rule aggregate: times_fired, last_triggered, example_run (latest match).
        """
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT rm.rule_id                       AS rule_id,
                       COUNT(*)                         AS times_fired,
                       MAX(rm.matched_at)               AS last_triggered,
                       (SELECT r2.run_id FROM rule_matches r2
                         WHERE r2.rule_id = rm.rule_id
                         ORDER BY r2.matched_at DESC, r2.id DESC LIMIT 1) AS example_run,
                       (SELECT r3.rule_version FROM rule_matches r3
                         WHERE r3.rule_id = rm.rule_id
                         ORDER BY r3.matched_at DESC, r3.id DESC LIMIT 1) AS rule_version,
                       (SELECT r4.category FROM rule_matches r4
                         WHERE r4.rule_id = rm.rule_id
                         ORDER BY r4.matched_at DESC, r4.id DESC LIMIT 1) AS category
                FROM rule_matches rm
                GROUP BY rm.rule_id
                ORDER BY times_fired DESC, rm.rule_id ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def rule_match_count(self) -> int:
        """Total stored rule match rows."""
        with self.connection() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM rule_matches").fetchone()[0])

    def get_rule_matches_for_run(self, run_id: str) -> list[dict[str, Any]]:
        """Return all stored rule_matches rows for a specific run_id."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM rule_matches WHERE run_id = ? ORDER BY step ASC, id ASC",
                (run_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_stale_rule_matches(self, catalog: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """
        Return all stored rule_matches whose rule_version differs from the
        current RULE_CATALOG version (Day 42 stale rule detection).
        """
        from analyzers.rule_catalog import (
            RULE_CATALOG,
            get_current_rule_version,
            is_rule_version_stale,
        )

        active_catalog = catalog if catalog is not None else RULE_CATALOG
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM rule_matches ORDER BY matched_at DESC, id DESC"
            ).fetchall()

        stale: list[dict[str, Any]] = []
        for r in rows:
            row_dict = dict(r)
            rid = str(row_dict.get("rule_id", ""))
            rec_ver = str(row_dict.get("rule_version", ""))
            if is_rule_version_stale(rid, rec_ver, catalog=active_catalog):
                row_dict["current_version"] = get_current_rule_version(rid, catalog=active_catalog)
                row_dict["is_stale"] = True
                stale.append(row_dict)
        return stale

    # -- Retention Policy (Day 39) ---------------------------------------------

    def delete_runs_older_than(self, cutoff_iso: str, dry_run: bool = False) -> list[str]:
        """
        Find (and optionally delete) all runs with timestamp < cutoff_iso.
        Deletes child rows from rule_matches, metrics, analysis, and steps first
        to respect foreign-key constraints, then deletes from runs.

        Returns the list of affected run_ids.
        """
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT run_id FROM runs WHERE timestamp < ? ORDER BY timestamp ASC",
                (cutoff_iso,),
            ).fetchall()
            run_ids = [str(r["run_id"]) for r in rows]

            if not dry_run and run_ids:
                placeholders = ",".join("?" for _ in run_ids)
                for child_table in ("rule_matches", "metrics", "analysis", "steps"):
                    conn.execute(
                        f"DELETE FROM {child_table} WHERE run_id IN ({placeholders})",
                        run_ids,
                    )
                conn.execute(
                    f"DELETE FROM runs WHERE run_id IN ({placeholders})",
                    run_ids,
                )

        return run_ids

    # -- Persistent API Keys (Tier 2) ------------------------------------------

    def create_api_key(
        self,
        *,
        key_id: str,
        key_prefix: str,
        key_hash: str,
        name: str,
        user_id: str = "service_account",
        tenant_id: str = "default",
        org_id: str = "default",
        scopes: list[str] | None = None,
        created_at: str | None = None,
        expires_at: str | None = None,
    ) -> dict[str, Any]:
        """Persist a hashed API key record (raw secret is never stored)."""
        now_iso = created_at or datetime.now(UTC).isoformat()
        scopes_list = [str(s) for s in (scopes or ["runs:read"])]
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO api_keys (
                    key_id, key_prefix, key_hash, name, user_id,
                    tenant_id, org_id, scopes_json, created_at, expires_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key_id,
                    key_prefix,
                    key_hash,
                    name,
                    user_id,
                    tenant_id,
                    org_id,
                    json.dumps(scopes_list),
                    now_iso,
                    expires_at,
                ),
            )
        return {
            "key_id": key_id,
            "key_prefix": key_prefix,
            "name": name,
            "user_id": user_id,
            "tenant_id": tenant_id,
            "org_id": org_id,
            "scopes": scopes_list,
            "created_at": now_iso,
            "expires_at": expires_at,
            "revoked_at": None,
            "last_used_at": None,
        }

    @staticmethod
    def _format_api_key_row(row: Any, *, include_hash: bool = False) -> dict[str, Any]:
        d = dict(row)
        try:
            scopes = json.loads(d.pop("scopes_json", "[]") or "[]")
        except Exception:
            scopes = []
        d["scopes"] = scopes
        if not include_hash:
            d.pop("key_hash", None)
        return d

    def get_api_key_by_hash(self, key_hash: str) -> dict[str, Any] | None:
        """Lookup a persisted API key by its SHA-256 hex digest."""
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM api_keys WHERE key_hash = ?",
                (key_hash,),
            ).fetchone()
        return self._format_api_key_row(row, include_hash=True) if row else None

    def get_api_key(
        self,
        key_id: str,
        tenant_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Fetch API key metadata (without hash) by key_id, optionally tenant-scoped."""
        with self.connection() as conn:
            if tenant_id is not None:
                row = conn.execute(
                    "SELECT * FROM api_keys WHERE key_id = ? AND tenant_id = ?",
                    (key_id, tenant_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM api_keys WHERE key_id = ?",
                    (key_id,),
                ).fetchone()
        return self._format_api_key_row(row, include_hash=False) if row else None

    def list_api_keys(
        self,
        tenant_id: str | None = None,
        include_revoked: bool = False,
    ) -> list[dict[str, Any]]:
        """List API key metadata rows, newest first, optionally scoped by tenant_id."""
        query = "SELECT * FROM api_keys"
        filters: list[str] = []
        params: list[Any] = []
        if tenant_id is not None:
            filters.append("tenant_id = ?")
            params.append(tenant_id)
        if not include_revoked:
            filters.append("revoked_at IS NULL")
        if filters:
            query += " WHERE " + " AND ".join(filters)
        query += " ORDER BY created_at DESC"
        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._format_api_key_row(r, include_hash=False) for r in rows]

    def revoke_api_key(self, key_id: str, tenant_id: str | None = None) -> bool:
        """Revoke an API key immediately. Returns True if a matching active key was revoked."""
        now_iso = datetime.now(UTC).isoformat()
        with self.connection() as conn:
            if tenant_id is not None:
                cur = conn.execute(
                    "UPDATE api_keys SET revoked_at = ? WHERE key_id = ? AND tenant_id = ? AND revoked_at IS NULL",
                    (now_iso, key_id, tenant_id),
                )
            else:
                cur = conn.execute(
                    "UPDATE api_keys SET revoked_at = ? WHERE key_id = ? AND revoked_at IS NULL",
                    (now_iso, key_id),
                )
            return cur.rowcount > 0

    def touch_api_key_usage(self, key_id: str) -> None:
        """Update last_used_at timestamp for an API key."""
        now_iso = datetime.now(UTC).isoformat()
        with self.connection() as conn:
            conn.execute(
                "UPDATE api_keys SET last_used_at = ? WHERE key_id = ?",
                (now_iso, key_id),
            )

    # -- Persistent Analysis Jobs (Tier 2) -------------------------------------

    def save_analysis_job(self, job_dict: dict[str, Any]) -> None:
        """Upsert an AnalysisJob payload into SQLite for crash/restart durability."""
        now_iso = datetime.now(UTC).isoformat()
        job_id = str(job_dict["job_id"])
        run_id = str(job_dict["run_id"])
        tenant_id = str(job_dict.get("tenant_id") or "default")
        status_val = job_dict.get("status", "queued")
        status_str = status_val.value if hasattr(status_val, "value") else str(status_val)
        created_at = str(job_dict.get("created_at") or now_iso)
        with self.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO analysis_jobs
                    (job_id, run_id, tenant_id, status, payload_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    run_id,
                    tenant_id,
                    status_str,
                    json.dumps(job_dict),
                    created_at,
                    now_iso,
                ),
            )

    def get_analysis_job(
        self,
        job_id: str,
        tenant_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Fetch a persisted AnalysisJob dict by job_id, optionally tenant-scoped."""
        with self.connection() as conn:
            if tenant_id is not None:
                row = conn.execute(
                    "SELECT payload_json FROM analysis_jobs WHERE job_id = ? AND tenant_id = ?",
                    (job_id, tenant_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT payload_json FROM analysis_jobs WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
        if not row or not row["payload_json"]:
            return None
        try:
            return json.loads(row["payload_json"])
        except Exception:
            return None

    def list_analysis_jobs(
        self,
        run_id: str | None = None,
        tenant_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List persisted AnalysisJob dicts, newest first."""
        query = "SELECT payload_json FROM analysis_jobs"
        filters: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            filters.append("run_id = ?")
            params.append(run_id)
        if tenant_id is not None:
            filters.append("tenant_id = ?")
            params.append(tenant_id)
        if filters:
            query += " WHERE " + " AND ".join(filters)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self.connection() as conn:
            rows = conn.execute(query, params).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            try:
                results.append(json.loads(r["payload_json"]))
            except Exception:
                pass
        return results

    def delete_expired_analysis_jobs(self, cutoff_iso: str) -> int:
        """Delete completed/failed analysis jobs older than cutoff_iso."""
        with self.connection() as conn:
            cur = conn.execute(
                "DELETE FROM analysis_jobs WHERE status IN ('completed', 'failed') AND updated_at < ?",
                (cutoff_iso,),
            )
            return cur.rowcount

    def clear_analysis_jobs(self) -> None:
        """Clear persisted analysis jobs (primarily for test resets)."""
        with self.connection() as conn:
            conn.execute("DELETE FROM analysis_jobs")

    # -- Shared SQL Rate Limit Buckets (Tier 2) --------------------------------

    def increment_rate_limit_bucket(
        self,
        bucket_key: str,
        window_seconds: int,
        now_ts: float | None = None,
    ) -> tuple[int, float]:
        """
        Atomically increment a fixed-window rate limit counter in SQLite.
        Returns (current_count, reset_at_epoch_seconds).
        """
        now = time.time() if now_ts is None else now_ts
        new_reset = now + float(window_seconds)
        with self.connection() as conn:
            row = conn.execute(
                "SELECT count, reset_at FROM rate_limit_buckets WHERE bucket_key = ?",
                (bucket_key,),
            ).fetchone()
            if row is None or float(row["reset_at"]) <= now:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO rate_limit_buckets (bucket_key, count, reset_at)
                    VALUES (?, 1, ?)
                    """,
                    (bucket_key, new_reset),
                )
                return 1, new_reset
            new_count = int(row["count"]) + 1
            reset_at = float(row["reset_at"])
            conn.execute(
                "UPDATE rate_limit_buckets SET count = ? WHERE bucket_key = ?",
                (new_count, bucket_key),
            )
            return new_count, reset_at

    def purge_expired_rate_limit_buckets(self, now_ts: float | None = None) -> int:
        """Remove expired rate limit buckets."""
        now = time.time() if now_ts is None else now_ts
        with self.connection() as conn:
            cur = conn.execute(
                "DELETE FROM rate_limit_buckets WHERE reset_at <= ?",
                (now,),
            )
            return cur.rowcount

    def clear_rate_limit_buckets(self) -> None:
        """Clear all rate limit buckets (primarily for test resets)."""
        with self.connection() as conn:
            conn.execute("DELETE FROM rate_limit_buckets")

    # -- Distributed OTLP Span Buffer (Tier 3) ---------------------------------

    def upsert_otlp_buffer(
        self,
        *,
        tenant_id: str,
        trace_id: str,
        org_id: str,
        spans: list[dict[str, Any]],
        resource_attrs: dict[str, Any],
        now_ts: float,
    ) -> None:
        """Append incoming OTLP spans into a shared SQL buffer row."""
        bkey = f"{tenant_id}::{trace_id}"
        with self.connection() as conn:
            row = conn.execute(
                "SELECT raw_spans_json, resource_attrs_json, first_seen_ts, batch_count "
                "FROM otlp_span_buffer WHERE buffer_key = ?",
                (bkey,),
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO otlp_span_buffer
                        (buffer_key, tenant_id, org_id, trace_id, raw_spans_json,
                         resource_attrs_json, first_seen_ts, last_updated_ts, batch_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        bkey,
                        tenant_id,
                        org_id,
                        trace_id,
                        json.dumps(spans),
                        json.dumps(resource_attrs),
                        now_ts,
                        now_ts,
                    ),
                )
            else:
                merged_spans = json.loads(row["raw_spans_json"] or "[]")
                merged_spans.extend(spans)
                merged_attrs = json.loads(row["resource_attrs_json"] or "{}")
                for k, v in resource_attrs.items():
                    if k not in merged_attrs or not merged_attrs[k]:
                        merged_attrs[k] = v
                conn.execute(
                    """
                    UPDATE otlp_span_buffer
                    SET raw_spans_json = ?, resource_attrs_json = ?,
                        last_updated_ts = ?, batch_count = ?
                    WHERE buffer_key = ?
                    """,
                    (
                        json.dumps(merged_spans),
                        json.dumps(merged_attrs),
                        now_ts,
                        int(row["batch_count"]) + 1,
                        bkey,
                    ),
                )

    def has_otlp_buffer(self, tenant_id: str, trace_id: str) -> bool:
        """Return True if a buffered OTLP trace exists in SQL."""
        bkey = f"{tenant_id}::{trace_id}"
        with self.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM otlp_span_buffer WHERE buffer_key = ?",
                (bkey,),
            ).fetchone()
        return row is not None

    @staticmethod
    def _decode_otlp_buffer_row(row: Any) -> dict[str, Any]:
        return {
            "trace_id": str(row["trace_id"]),
            "tenant_id": str(row["tenant_id"]),
            "org_id": str(row["org_id"]),
            "raw_spans": json.loads(row["raw_spans_json"] or "[]"),
            "resource_attrs": json.loads(row["resource_attrs_json"] or "{}"),
            "first_seen_ts": float(row["first_seen_ts"]),
            "last_updated_ts": float(row["last_updated_ts"]),
            "batch_count": int(row["batch_count"]),
        }

    def pop_otlp_buffer(self, tenant_id: str, trace_id: str) -> dict[str, Any] | None:
        """Atomically fetch and remove a buffered OTLP trace."""
        bkey = f"{tenant_id}::{trace_id}"
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM otlp_span_buffer WHERE buffer_key = ?",
                (bkey,),
            ).fetchone()
            if row is None:
                return None
            conn.execute("DELETE FROM otlp_span_buffer WHERE buffer_key = ?", (bkey,))
        return self._decode_otlp_buffer_row(row)

    def pop_expired_otlp_buffers(self, cutoff_ts: float) -> list[dict[str, Any]]:
        """Atomically pop all buffered OTLP traces whose last_updated_ts <= cutoff_ts."""
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM otlp_span_buffer WHERE last_updated_ts <= ?",
                (cutoff_ts,),
            ).fetchall()
            if rows:
                conn.execute(
                    "DELETE FROM otlp_span_buffer WHERE last_updated_ts <= ?",
                    (cutoff_ts,),
                )
        return [self._decode_otlp_buffer_row(r) for r in rows]

    def pop_all_otlp_buffers(self, tenant_id: str | None = None) -> list[dict[str, Any]]:
        """Pop all buffered OTLP traces, optionally filtered by tenant_id."""
        with self.connection() as conn:
            if tenant_id is not None:
                rows = conn.execute(
                    "SELECT * FROM otlp_span_buffer WHERE tenant_id = ?",
                    (tenant_id,),
                ).fetchall()
                if rows:
                    conn.execute(
                        "DELETE FROM otlp_span_buffer WHERE tenant_id = ?",
                        (tenant_id,),
                    )
            else:
                rows = conn.execute("SELECT * FROM otlp_span_buffer").fetchall()
                if rows:
                    conn.execute("DELETE FROM otlp_span_buffer")
        return [self._decode_otlp_buffer_row(r) for r in rows]

    def count_otlp_buffers(
        self,
        tenant_id: str | None = None,
        trace_id: str | None = None,
    ) -> tuple[int, int]:
        """Return (pending_trace_count, pending_span_count)."""
        with self.connection() as conn:
            if trace_id is not None:
                bkey = f"{tenant_id or 'default'}::{trace_id}"
                rows = conn.execute(
                    "SELECT raw_spans_json FROM otlp_span_buffer WHERE buffer_key = ?",
                    (bkey,),
                ).fetchall()
            elif tenant_id is not None:
                rows = conn.execute(
                    "SELECT raw_spans_json FROM otlp_span_buffer WHERE tenant_id = ?",
                    (tenant_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT raw_spans_json FROM otlp_span_buffer").fetchall()
        span_total = sum(len(json.loads(r["raw_spans_json"] or "[]")) for r in rows)
        return len(rows), span_total

    def clear_otlp_buffers(self) -> None:
        """Clear all buffered OTLP traces."""
        with self.connection() as conn:
            conn.execute("DELETE FROM otlp_span_buffer")

    # -- Utility ---------------------------------------------------------------

    def table_counts(self) -> dict[str, int]:
        """Return row count for each table - useful for checkpoint verification."""
        counts = {}
        with self.connection() as conn:
            for table in ("runs", "steps", "analysis", "metrics", "llm_cache"):
                row = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
                counts[table] = row[0]
        return counts
