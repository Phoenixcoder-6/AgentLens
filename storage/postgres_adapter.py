"""
storage/postgres_adapter.py — PostgreSQL Storage Adapter Implementation
========================================================================
AgentLens v2.1 (Day 68): Production-grade, fail-loud PostgreSQL storage adapter
driven by AGENTLENS_DB_URL=postgresql://...

Features:
    - URL/DSN parsing supporting credentials, host, port, dbname, and query parameters.
    - Full PostgreSQL DDL with JSONB, TIMESTAMPTZ, BIGSERIAL, and index creation.
    - Fail-loud architecture: Eliminates silent mock fallback on connection failures.
    - Exponential backoff retry with jitter on transient network/cluster disconnects.
    - Custom diagnostic exceptions: PostgresDriverMissingError and PostgresConnectionError.
    - Live query execution for PostgreSQL when driver and cluster are present.
    - Deterministic in-memory mock engine when explicitly requested via mock_mode=True.
"""

from __future__ import annotations

import json
import logging
import random
import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, unquote, urlparse

from schema.models import SCHEMA_VERSION
from storage.base_adapter import BaseStorageAdapter

if TYPE_CHECKING:
    from normalizer.normalizer import NormalizedRun

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# PostgreSQL Storage Exceptions (Day 68 Fail-Loud Architecture)
# ─────────────────────────────────────────────────────────────────────────────


class PostgresStorageError(Exception):
    """Base exception for PostgreSQL storage adapter failures."""


class PostgresDriverMissingError(PostgresStorageError):
    """Raised when neither psycopg2 nor psycopg is installed and mock_mode is False."""


class PostgresConnectionError(PostgresStorageError):
    """Raised when live PostgreSQL connection fails after exhausting retries."""

    def __init__(
        self,
        message: str,
        host: str,
        port: int,
        database: str,
        user: str | None = None,
        attempts: int = 1,
        original_exception: Exception | None = None,
    ) -> None:
        super().__init__(message)
        self.host = host
        self.port = port
        self.database = database
        self.user = user
        self.attempts = attempts
        self.original_exception = original_exception


# ─────────────────────────────────────────────────────────────────────────────
# PostgreSQL DDL Statements
# ─────────────────────────────────────────────────────────────────────────────

PG_CREATE_RUNS = """
CREATE TABLE IF NOT EXISTS runs (
    run_id           TEXT PRIMARY KEY,
    workflow         TEXT NOT NULL,
    timestamp        TIMESTAMPTZ NOT NULL,
    status           TEXT NOT NULL,
    total_latency_ms DOUBLE PRECISION DEFAULT 0.0,
    total_tokens     INTEGER DEFAULT 0,
    schema_version   TEXT NOT NULL,
    trace_path       TEXT,
    trace_json       JSONB,
    expected_output  TEXT,
    tenant_id        TEXT NOT NULL DEFAULT 'default',
    org_id           TEXT NOT NULL DEFAULT 'default'
);
""".strip()

PG_CREATE_STEPS = """
CREATE TABLE IF NOT EXISTS steps (
    id                 BIGSERIAL PRIMARY KEY,
    run_id             TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    step               INTEGER NOT NULL,
    agent              TEXT NOT NULL,
    status             TEXT NOT NULL,
    latency_ms         DOUBLE PRECISION DEFAULT 0.0,
    tokens_prompt      INTEGER DEFAULT 0,
    tokens_completion  INTEGER DEFAULT 0,
    tokens_total       INTEGER DEFAULT 0,
    diff_summary       TEXT DEFAULT '',
    error              TEXT,
    timestamp          TIMESTAMPTZ NOT NULL,
    schema_version     TEXT NOT NULL,
    tenant_id          TEXT NOT NULL DEFAULT 'default',
    org_id             TEXT NOT NULL DEFAULT 'default',
    CONSTRAINT uq_pg_run_step UNIQUE (run_id, step)
);
""".strip()

PG_CREATE_ANALYSIS = """
CREATE TABLE IF NOT EXISTS analysis (
    id             BIGSERIAL PRIMARY KEY,
    run_id         TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    step           INTEGER,
    analyzer       TEXT NOT NULL,
    category       TEXT,
    verdict        TEXT,
    confidence     DOUBLE PRECISION DEFAULT 0.0,
    details_json   JSONB,
    timestamp      TIMESTAMPTZ NOT NULL,
    schema_version TEXT NOT NULL,
    tenant_id      TEXT NOT NULL DEFAULT 'default',
    org_id         TEXT NOT NULL DEFAULT 'default'
);
""".strip()

PG_CREATE_METRICS = """
CREATE TABLE IF NOT EXISTS metrics (
    id             BIGSERIAL PRIMARY KEY,
    run_id         TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    step           INTEGER,
    agent          TEXT,
    metric_name    TEXT NOT NULL,
    metric_value   DOUBLE PRECISION,
    metric_unit    TEXT DEFAULT '',
    timestamp      TIMESTAMPTZ NOT NULL,
    schema_version TEXT NOT NULL,
    tenant_id      TEXT NOT NULL DEFAULT 'default',
    org_id         TEXT NOT NULL DEFAULT 'default'
);
""".strip()

PG_CREATE_RULE_MATCHES = """
CREATE TABLE IF NOT EXISTS rule_matches (
    id           BIGSERIAL PRIMARY KEY,
    run_id       TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    rule_id      TEXT NOT NULL,
    rule_version TEXT NOT NULL DEFAULT '1.0.0',
    category     TEXT,
    severity     TEXT,
    agent        TEXT,
    step         INTEGER,
    description  TEXT,
    matched_at   TIMESTAMPTZ NOT NULL
);
""".strip()

PG_CREATE_API_KEYS = """
CREATE TABLE IF NOT EXISTS api_keys (
    key_id       TEXT PRIMARY KEY,
    key_prefix   TEXT NOT NULL,
    key_hash     TEXT NOT NULL UNIQUE,
    name         TEXT NOT NULL,
    user_id      TEXT NOT NULL,
    tenant_id    TEXT NOT NULL DEFAULT 'default',
    org_id       TEXT NOT NULL DEFAULT 'default',
    scopes_json  JSONB NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL,
    expires_at   TIMESTAMPTZ,
    revoked_at   TIMESTAMPTZ,
    last_used_at TIMESTAMPTZ
);
""".strip()

PG_CREATE_ANALYSIS_JOBS = """
CREATE TABLE IF NOT EXISTS analysis_jobs (
    job_id       TEXT PRIMARY KEY,
    run_id       TEXT NOT NULL,
    tenant_id    TEXT NOT NULL DEFAULT 'default',
    status       TEXT NOT NULL,
    payload_json JSONB NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL,
    updated_at   TIMESTAMPTZ NOT NULL
);
""".strip()

PG_CREATE_RATE_LIMIT_BUCKETS = """
CREATE TABLE IF NOT EXISTS rate_limit_buckets (
    bucket_key   TEXT PRIMARY KEY,
    count        INTEGER NOT NULL DEFAULT 0,
    reset_at     DOUBLE PRECISION NOT NULL
);
""".strip()

PG_CREATE_OTLP_SPAN_BUFFER = """
CREATE TABLE IF NOT EXISTS otlp_span_buffer (
    buffer_key          TEXT PRIMARY KEY,
    tenant_id           TEXT NOT NULL DEFAULT 'default',
    org_id              TEXT NOT NULL DEFAULT 'default',
    trace_id            TEXT NOT NULL,
    raw_spans_json      JSONB NOT NULL,
    resource_attrs_json JSONB NOT NULL,
    first_seen_ts       DOUBLE PRECISION NOT NULL,
    last_updated_ts     DOUBLE PRECISION NOT NULL,
    batch_count         INTEGER NOT NULL DEFAULT 1
);
""".strip()

PG_INDICES = [
    "CREATE INDEX IF NOT EXISTS idx_pg_steps_run_step ON steps(run_id, step);",
    "CREATE INDEX IF NOT EXISTS idx_pg_metrics_run_step ON metrics(run_id, step);",
    "CREATE INDEX IF NOT EXISTS idx_pg_analysis_run_step ON analysis(run_id, step);",
    "CREATE INDEX IF NOT EXISTS idx_pg_rule_matches_rule_id ON rule_matches(rule_id);",
    "CREATE INDEX IF NOT EXISTS idx_pg_rule_matches_run_id ON rule_matches(run_id);",
    "CREATE INDEX IF NOT EXISTS idx_pg_runs_tenant_timestamp ON runs(tenant_id, timestamp DESC);",
    "CREATE INDEX IF NOT EXISTS idx_pg_runs_tenant_run_id ON runs(tenant_id, run_id);",
    "CREATE INDEX IF NOT EXISTS idx_pg_steps_tenant_run_id ON steps(tenant_id, run_id);",
    "CREATE INDEX IF NOT EXISTS idx_pg_analysis_tenant_run_id ON analysis(tenant_id, run_id);",
    "CREATE INDEX IF NOT EXISTS idx_pg_metrics_tenant_run_id ON metrics(tenant_id, run_id);",
    "CREATE INDEX IF NOT EXISTS idx_pg_api_keys_hash ON api_keys(key_hash);",
    "CREATE INDEX IF NOT EXISTS idx_pg_api_keys_tenant ON api_keys(tenant_id, revoked_at);",
    "CREATE INDEX IF NOT EXISTS idx_pg_analysis_jobs_tenant_created ON analysis_jobs(tenant_id, created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_pg_analysis_jobs_run_id ON analysis_jobs(run_id);",
    "CREATE INDEX IF NOT EXISTS idx_pg_rate_limit_reset ON rate_limit_buckets(reset_at);",
    "CREATE INDEX IF NOT EXISTS idx_pg_otlp_buffer_updated ON otlp_span_buffer(last_updated_ts);",
    "CREATE INDEX IF NOT EXISTS idx_pg_otlp_buffer_tenant ON otlp_span_buffer(tenant_id, trace_id);",
]

PG_RLS_TABLES = (
    "runs",
    "steps",
    "analysis",
    "metrics",
    "api_keys",
    "analysis_jobs",
    "otlp_span_buffer",
)

PG_RLS_STATEMENTS = [
    stmt
    for tbl in PG_RLS_TABLES
    for stmt in (
        f"ALTER TABLE {tbl} ENABLE ROW LEVEL SECURITY;",
        f"DROP POLICY IF EXISTS {tbl}_tenant_isolation ON {tbl};",
        (
            f"CREATE POLICY {tbl}_tenant_isolation ON {tbl} "
            f"USING (current_setting('app.current_tenant', true) IS NULL "
            f"OR current_setting('app.current_tenant', true) = '' "
            f"OR tenant_id = current_setting('app.current_tenant', true));"
        ),
    )
]

PG_ALL_DDL = [
    PG_CREATE_RUNS,
    PG_CREATE_STEPS,
    PG_CREATE_ANALYSIS,
    PG_CREATE_METRICS,
    PG_CREATE_RULE_MATCHES,
    PG_CREATE_API_KEYS,
    PG_CREATE_ANALYSIS_JOBS,
    PG_CREATE_RATE_LIMIT_BUCKETS,
    PG_CREATE_OTLP_SPAN_BUFFER,
    *PG_INDICES,
]


class _MockPostgresStore:
    """In-memory store simulating PostgreSQL persistence during offline tests."""

    def __init__(self) -> None:
        self.runs: dict[str, dict[str, Any]] = {}
        self.steps: list[dict[str, Any]] = []
        self.analysis: list[dict[str, Any]] = []
        self.metrics: list[dict[str, Any]] = []
        self.rule_matches: list[dict[str, Any]] = []
        self.api_keys: dict[str, dict[str, Any]] = {}
        self.analysis_jobs: dict[str, dict[str, Any]] = {}
        self.rate_limit_buckets: dict[str, tuple[int, float]] = {}
        self.otlp_span_buffer: dict[str, dict[str, Any]] = {}
        self.current_session_tenant: str | None = None
        self.initialized: bool = False

    def clear(self) -> None:
        self.runs.clear()
        self.steps.clear()
        self.analysis.clear()
        self.metrics.clear()
        self.rule_matches.clear()
        self.api_keys.clear()
        self.analysis_jobs.clear()
        self.rate_limit_buckets.clear()
        self.otlp_span_buffer.clear()
        self.current_session_tenant = None
        self.initialized = False


class PostgreSQLStorageAdapter(BaseStorageAdapter):
    """
    PostgreSQL-backed storage adapter implementing BaseStorageAdapter.

    Configured via a standard PostgreSQL connection URI:
        postgresql://[user[:password]@][netloc][:port][/dbname][?param1=value1&...]

    Fail-Loud Architecture (Day 68):
        - When mock_mode=False (default), missing drivers or unreachable databases
          raise explicit, structured exceptions rather than silently falling back
          to in-memory mock storage.
        - Network transient failures retry with exponential backoff and randomized jitter.
    """

    def __init__(
        self,
        connection_url: str,
        mock_mode: bool = False,
        max_retries: int = 3,
        retry_delay: float = 0.2,
        backoff_factor: float = 2.0,
        jitter: bool = True,
        **kwargs: Any,
    ) -> None:
        self.connection_url = connection_url
        self.mock_mode = mock_mode
        self.max_retries = max(1, max_retries)
        self.retry_delay = max(0.01, retry_delay)
        self.backoff_factor = max(1.0, backoff_factor)
        self.jitter = jitter

        self._parsed_url = self._parse_connection_url(connection_url)
        self._mock_store = _MockPostgresStore()
        self._live_conn: Any = None
        self._driver: str | None = None

        if not self.mock_mode:
            self._driver = self._detect_driver()
            # In Day 68 fail-loud architecture, we NEVER silently flip self.mock_mode = True.

    @staticmethod
    def _parse_connection_url(url: str) -> dict[str, Any]:
        """Parse PostgreSQL connection URL into component parts."""
        parsed = urlparse(url)
        netloc = parsed.netloc

        user: str | None = None
        password: str | None = None
        host: str = "localhost"
        port: int = 5432

        if "@" in netloc:
            auth, host_port = netloc.split("@", 1)
            if ":" in auth:
                u, p = auth.split(":", 1)
                user = unquote(u)
                password = unquote(p)
            else:
                user = unquote(auth)
        else:
            host_port = netloc

        if ":" in host_port:
            h, pt = host_port.split(":", 1)
            host = h or "localhost"
            try:
                port = int(pt)
            except ValueError:
                port = 5432
        else:
            host = host_port or "localhost"

        database = parsed.path.lstrip("/") or "agentlens"
        query_params = {k: v[0] for k, v in parse_qs(parsed.query).items()}

        return {
            "scheme": parsed.scheme,
            "user": user,
            "password": password,
            "host": host,
            "port": port,
            "database": database,
            "sslmode": query_params.get("sslmode", "prefer"),
            "params": query_params,
        }

    def _detect_driver(self) -> str | None:
        """Detect available PostgreSQL drivers."""
        try:
            import psycopg2  # noqa: F401

            return "psycopg2"
        except ImportError:
            pass
        try:
            import psycopg  # noqa: F401

            return "psycopg"
        except ImportError:
            pass
        return None

    def _raw_connect(self) -> Any:
        """Establish a single live PostgreSQL connection using the detected driver."""
        if self._driver == "psycopg2":
            import psycopg2

            return psycopg2.connect(
                dbname=self._parsed_url["database"],
                user=self._parsed_url["user"],
                password=self._parsed_url["password"],
                host=self._parsed_url["host"],
                port=self._parsed_url["port"],
                sslmode=self._parsed_url.get("sslmode", "prefer"),
            )
        elif self._driver == "psycopg":
            import psycopg

            return psycopg.connect(
                dbname=self._parsed_url["database"],
                user=self._parsed_url["user"],
                password=self._parsed_url["password"],
                host=self._parsed_url["host"],
                port=self._parsed_url["port"],
                sslmode=self._parsed_url.get("sslmode", "prefer"),
            )
        raise PostgresDriverMissingError(
            "No PostgreSQL driver installed (neither psycopg2 nor psycopg found). "
            f"Cannot connect to PostgreSQL at {self._parsed_url['host']}:{self._parsed_url['port']}. "
            "Please install psycopg2-binary or psycopg, or explicitly pass mock_mode=True for offline testing."
        )

    def _connect_with_retry(self) -> Any:
        """
        Connect to PostgreSQL with structured retry backoff and randomized jitter.
        Fails loud if driver is missing or all attempts are exhausted.
        """
        if self._driver is None:
            raise PostgresDriverMissingError(
                "No PostgreSQL driver installed (neither psycopg2 nor psycopg found). "
                f"Cannot connect to PostgreSQL at {self._parsed_url['host']}:{self._parsed_url['port']}. "
                "Please install psycopg2-binary or psycopg, or explicitly pass mock_mode=True for offline testing."
            )

        host = self._parsed_url["host"]
        port = self._parsed_url["port"]
        database = self._parsed_url["database"]
        user = self._parsed_url.get("user")

        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                conn = self._raw_connect()
                logger.info(
                    "[PostgreSQLStorageAdapter] Connected to %s:%d/%s (attempt %d/%d).",
                    host,
                    port,
                    database,
                    attempt,
                    self.max_retries,
                )
                return conn
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "[PostgreSQLStorageAdapter] Connection attempt %d/%d to %s:%d/%s failed: %s",
                    attempt,
                    self.max_retries,
                    host,
                    port,
                    database,
                    exc,
                )
                if attempt < self.max_retries:
                    delay = self.retry_delay * (self.backoff_factor ** (attempt - 1))
                    if self.jitter:
                        delay += random.uniform(0.01, max(0.02, 0.1 * delay))
                    time.sleep(delay)

        # Fail-loud: Never fall back to mock store in production!
        err_msg = (
            f"Failed to connect to PostgreSQL at {host}:{port}/{database} after "
            f"{self.max_retries} attempts: {last_exc}"
        )
        logger.error("[PostgreSQLStorageAdapter] %s", err_msg)
        raise PostgresConnectionError(
            err_msg,
            host=host,
            port=port,
            database=database,
            user=user,
            attempts=self.max_retries,
            original_exception=last_exc,
        ) from last_exc

    def get_connection_info(self, mask_password: bool = True) -> dict[str, Any]:
        """Return parsed connection parameters."""
        info = dict(self._parsed_url)
        if mask_password and info.get("password"):
            info["password"] = "******"
        info["driver"] = self._driver if not self.mock_mode else "mock"
        info["mock_mode"] = self.mock_mode
        return info

    def get_ddl(self) -> list[str]:
        """Return all PostgreSQL DDL statements."""
        return list(PG_ALL_DDL)

    def get_rls_ddl(self) -> list[str]:
        """Return PostgreSQL Row-Level Security (RLS) policy DDL statements."""
        return list(PG_RLS_STATEMENTS)

    def set_session_tenant(self, tenant_id: str | None) -> None:
        """
        Bind the PostgreSQL session GUC `app.current_tenant` for Row-Level Security.
        Passing None or '' clears the session restriction (global admin context).
        """
        val = tenant_id or ""
        if self.mock_mode:
            self._mock_store.current_session_tenant = tenant_id
            return
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            cur.execute("SELECT set_config('app.current_tenant', %s, false);", (val,))
        self._live_conn.commit()

    def initialize(self) -> None:
        """Create tables and indexes in PostgreSQL database."""
        if self.mock_mode:
            self._mock_store.initialized = True
            return

        conn = self._connect_with_retry()
        try:
            with conn.cursor() as cur:
                for ddl in PG_ALL_DDL:
                    cur.execute(ddl)
            conn.commit()
            self._live_conn = conn
        except Exception as exc:
            try:
                conn.close()
            except Exception:
                pass
            raise PostgresConnectionError(
                f"Failed to initialize PostgreSQL schema at {self._parsed_url['host']}: {exc}",
                host=self._parsed_url["host"],
                port=self._parsed_url["port"],
                database=self._parsed_url["database"],
                user=self._parsed_url["user"],
                original_exception=exc,
            ) from exc

    def is_healthy(self) -> bool:
        """Check if storage connection is healthy and responsive."""
        if self.mock_mode:
            return self._mock_store.initialized
        try:
            return self.ping()
        except Exception:
            return False

    def ping(self) -> bool:
        """Verify database connectivity by executing 'SELECT 1;'."""
        if self.mock_mode:
            return True
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            cur.execute("SELECT 1;")
            cur.fetchone()
        return True

    def close(self) -> None:
        """Close connections."""
        if self._live_conn is not None:
            try:
                self._live_conn.close()
            except Exception:
                pass
            self._live_conn = None

    def save_run(
        self,
        run: NormalizedRun,
        trace_json: str | None = None,
        trace_path: str | None = None,
    ) -> None:
        """Persist a complete NormalizedRun, steps, and metrics."""
        ts = _iso(run.timestamp)
        status_str = run.status.value if hasattr(run.status, "value") else str(run.status)
        t_id = getattr(run, "tenant_id", "default") or "default"
        o_id = getattr(run, "org_id", "default") or "default"

        if self.mock_mode:
            self._mock_store.runs[run.run_id] = {
                "run_id": run.run_id,
                "workflow": run.workflow,
                "timestamp": ts,
                "status": status_str,
                "total_latency_ms": run.total_latency_ms,
                "total_tokens": run.total_tokens,
                "schema_version": SCHEMA_VERSION,
                "trace_path": trace_path,
                "trace_json": trace_json,
                "expected_output": run.expected_output,
                "tenant_id": t_id,
                "org_id": o_id,
            }

            for step in run.steps:
                step_status = (
                    step.status.value if hasattr(step.status, "value") else str(step.status)
                )
                step_ts = _iso(step.timestamp)
                s_tid = getattr(step, "tenant_id", t_id) or t_id
                s_oid = getattr(step, "org_id", o_id) or o_id
                self._mock_store.steps.append(
                    {
                        "run_id": run.run_id,
                        "step": step.step,
                        "agent": step.agent,
                        "status": step_status,
                        "latency_ms": step.latency_ms,
                        "tokens_prompt": step.tokens.prompt,
                        "tokens_completion": step.tokens.completion,
                        "tokens_total": step.tokens.total,
                        "diff_summary": step.diff_summary or "",
                        "error": step.error,
                        "timestamp": step_ts,
                        "schema_version": SCHEMA_VERSION,
                        "tenant_id": s_tid,
                        "org_id": s_oid,
                    }
                )

                # Metrics
                self._mock_store.metrics.append(
                    {
                        "run_id": run.run_id,
                        "step": step.step,
                        "agent": step.agent,
                        "metric_name": "latency_ms",
                        "metric_value": step.latency_ms,
                        "metric_unit": "ms",
                        "timestamp": step_ts,
                        "schema_version": SCHEMA_VERSION,
                        "tenant_id": s_tid,
                        "org_id": s_oid,
                    }
                )
                self._mock_store.metrics.append(
                    {
                        "run_id": run.run_id,
                        "step": step.step,
                        "agent": step.agent,
                        "metric_name": "tokens_total",
                        "metric_value": float(step.tokens.total),
                        "metric_unit": "tokens",
                        "timestamp": step_ts,
                        "schema_version": SCHEMA_VERSION,
                        "tenant_id": s_tid,
                        "org_id": s_oid,
                    }
                )
            return

        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()

        with self._live_conn.cursor() as cur:
            # 1. Upsert runs
            upsert_run_sql = """
            INSERT INTO runs (run_id, workflow, timestamp, status, total_latency_ms, total_tokens, schema_version, trace_path, trace_json, expected_output, tenant_id, org_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (run_id) DO UPDATE SET
                workflow = EXCLUDED.workflow,
                timestamp = EXCLUDED.timestamp,
                status = EXCLUDED.status,
                total_latency_ms = EXCLUDED.total_latency_ms,
                total_tokens = EXCLUDED.total_tokens,
                schema_version = EXCLUDED.schema_version,
                trace_path = EXCLUDED.trace_path,
                trace_json = EXCLUDED.trace_json,
                expected_output = EXCLUDED.expected_output,
                tenant_id = EXCLUDED.tenant_id,
                org_id = EXCLUDED.org_id;
            """
            cur.execute(
                upsert_run_sql,
                (
                    run.run_id,
                    run.workflow,
                    ts,
                    status_str,
                    run.total_latency_ms,
                    run.total_tokens,
                    SCHEMA_VERSION,
                    trace_path,
                    trace_json,
                    run.expected_output,
                    t_id,
                    o_id,
                ),
            )

            # 2. Upsert steps
            upsert_step_sql = """
            INSERT INTO steps (run_id, step, agent, status, latency_ms, tokens_prompt, tokens_completion, tokens_total, diff_summary, error, timestamp, schema_version, tenant_id, org_id)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (run_id, step) DO UPDATE SET
                agent = EXCLUDED.agent,
                status = EXCLUDED.status,
                latency_ms = EXCLUDED.latency_ms,
                tokens_prompt = EXCLUDED.tokens_prompt,
                tokens_completion = EXCLUDED.tokens_completion,
                tokens_total = EXCLUDED.tokens_total,
                diff_summary = EXCLUDED.diff_summary,
                error = EXCLUDED.error,
                timestamp = EXCLUDED.timestamp,
                schema_version = EXCLUDED.schema_version,
                tenant_id = EXCLUDED.tenant_id,
                org_id = EXCLUDED.org_id;
            """
            for step in run.steps:
                step_status = (
                    step.status.value if hasattr(step.status, "value") else str(step.status)
                )
                step_ts = _iso(step.timestamp)
                s_tid = getattr(step, "tenant_id", t_id) or t_id
                s_oid = getattr(step, "org_id", o_id) or o_id
                cur.execute(
                    upsert_step_sql,
                    (
                        run.run_id,
                        step.step,
                        step.agent,
                        step_status,
                        step.latency_ms,
                        step.tokens.prompt,
                        step.tokens.completion,
                        step.tokens.total,
                        step.diff_summary or "",
                        step.error,
                        step_ts,
                        SCHEMA_VERSION,
                        s_tid,
                        s_oid,
                    ),
                )

                # Metrics
                insert_metric_sql = """
                INSERT INTO metrics (run_id, step, agent, metric_name, metric_value, metric_unit, timestamp, schema_version, tenant_id, org_id)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                """
                cur.execute(
                    insert_metric_sql,
                    (
                        run.run_id,
                        step.step,
                        step.agent,
                        "latency_ms",
                        step.latency_ms,
                        "ms",
                        step_ts,
                        SCHEMA_VERSION,
                        s_tid,
                        s_oid,
                    ),
                )
                cur.execute(
                    insert_metric_sql,
                    (
                        run.run_id,
                        step.step,
                        step.agent,
                        "tokens_total",
                        float(step.tokens.total),
                        "tokens",
                        step_ts,
                        SCHEMA_VERSION,
                        s_tid,
                        s_oid,
                    ),
                )

        self._live_conn.commit()

    def get_run(
        self,
        run_id: str,
        tenant_id: str | None = None,
        *,
        hydrate_blobs: bool = False,
        blob_store: Any | None = None,
    ) -> dict[str, Any] | None:
        """Fetch a single run by run_id, optionally scoped by tenant_id and hydrating >64KB blobs."""
        result: dict[str, Any] | None = None
        eff_tenant = (
            tenant_id
            if tenant_id is not None
            else (self._mock_store.current_session_tenant if self.mock_mode else None)
        )
        if self.mock_mode:
            r = self._mock_store.runs.get(run_id)
            if r is not None and eff_tenant is not None:
                if r.get("tenant_id", "default") != eff_tenant:
                    return None
            result = dict(r) if r is not None else None
        else:
            if self._live_conn is None:
                self._live_conn = self._connect_with_retry()

            with self._live_conn.cursor() as cur:
                if tenant_id is not None:
                    cur.execute(
                        "SELECT * FROM runs WHERE run_id = %s AND tenant_id = %s;",
                        (run_id, tenant_id),
                    )
                else:
                    cur.execute("SELECT * FROM runs WHERE run_id = %s;", (run_id,))
                row = cur.fetchone()
                if row is not None:
                    colnames = [desc[0] for desc in cur.description]
                    result = dict(zip(colnames, row, strict=False))

        if hydrate_blobs and result and result.get("trace_json"):
            try:
                from storage.blob_store import hydrate_trace_json

                result["trace_json"] = hydrate_trace_json(
                    str(result["trace_json"]), blob_store=blob_store
                )
            except Exception as exc:
                logger.warning(
                    "[PostgreSQLStorageAdapter] Blob hydration failed for %s: %s", run_id, exc
                )
        return result

    def list_runs(
        self,
        limit: int = 50,
        status_filter: str | None = None,
        workflow_filter: str | None = None,
        tenant_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """List recent runs, newest first, optionally scoped by tenant_id."""
        if self.mock_mode:
            eff_tenant = (
                tenant_id if tenant_id is not None else self._mock_store.current_session_tenant
            )
            results = list(self._mock_store.runs.values())
            if eff_tenant is not None:
                results = [r for r in results if r.get("tenant_id", "default") == eff_tenant]
            if status_filter:
                results = [r for r in results if r["status"] == status_filter]
            if workflow_filter:
                results = [r for r in results if r["workflow"] == workflow_filter]
            results.sort(key=lambda r: r["timestamp"], reverse=True)
            return results[:limit]

        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()

        query = "SELECT run_id, workflow, timestamp, status, total_latency_ms, total_tokens, tenant_id, org_id FROM runs"
        params: list[Any] = []
        filters: list[str] = []
        if tenant_id is not None:
            filters.append("tenant_id = %s")
            params.append(tenant_id)
        if status_filter:
            filters.append("status = %s")
            params.append(status_filter)
        if workflow_filter:
            filters.append("workflow = %s")
            params.append(workflow_filter)
        if filters:
            query += " WHERE " + " AND ".join(filters)
        query += " ORDER BY timestamp DESC LIMIT %s;"
        params.append(limit)

        with self._live_conn.cursor() as cur:
            cur.execute(query, tuple(params))
            rows = cur.fetchall()
            colnames = [desc[0] for desc in cur.description]
            return [dict(zip(colnames, r, strict=False)) for r in rows]

    def save_analysis(
        self,
        run_id: str,
        analyzer: str,
        timestamp: str,
        schema_version: str = SCHEMA_VERSION,
        step: int | None = None,
        category: str | None = None,
        verdict: str | None = None,
        confidence: float = 0.0,
        details: dict[str, Any] | None = None,
        tenant_id: str = "default",
        org_id: str = "default",
    ) -> None:
        """Persist an analyzer result row."""
        if self.mock_mode:
            self._mock_store.analysis.append(
                {
                    "run_id": run_id,
                    "step": step,
                    "analyzer": analyzer,
                    "category": category,
                    "verdict": verdict,
                    "confidence": confidence,
                    "details_json": json.dumps(details or {}),
                    "timestamp": timestamp,
                    "schema_version": schema_version,
                    "tenant_id": tenant_id,
                    "org_id": org_id,
                }
            )
            return

        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()

        sql = """
        INSERT INTO analysis (run_id, step, analyzer, category, verdict, confidence, details_json, timestamp, schema_version, tenant_id, org_id)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
        """
        with self._live_conn.cursor() as cur:
            cur.execute(
                sql,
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
        self._live_conn.commit()

    def query_metrics(
        self,
        run_id: str,
        metric_name: str | None = None,
        tenant_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query metrics for a specific run."""
        if self.mock_mode:
            res = [m for m in self._mock_store.metrics if m["run_id"] == run_id]
            if tenant_id is not None:
                res = [m for m in res if m.get("tenant_id", "default") == tenant_id]
            if metric_name:
                res = [m for m in res if m["metric_name"] == metric_name]
            return res

        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()

        query = "SELECT * FROM metrics WHERE run_id = %s"
        params: list[Any] = [run_id]
        if tenant_id is not None:
            query += " AND tenant_id = %s"
            params.append(tenant_id)
        if metric_name:
            query += " AND metric_name = %s"
            params.append(metric_name)
        query += " ORDER BY step ASC, metric_name ASC;"

        with self._live_conn.cursor() as cur:
            cur.execute(query, tuple(params))
            rows = cur.fetchall()
            colnames = [desc[0] for desc in cur.description]
            return [dict(zip(colnames, r, strict=False)) for r in rows]

    def get_steps(self, run_id: str, tenant_id: str | None = None) -> list[dict[str, Any]]:
        """Fetch all steps for a run ordered by step index, optionally scoped by tenant_id."""
        if self.mock_mode:
            res = [s for s in self._mock_store.steps if s["run_id"] == run_id]
            if tenant_id is not None:
                res = [s for s in res if s.get("tenant_id", "default") == tenant_id]
            res.sort(key=lambda s: s["step"])
            return res

        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()

        with self._live_conn.cursor() as cur:
            if tenant_id is not None:
                cur.execute(
                    "SELECT * FROM steps WHERE run_id = %s AND tenant_id = %s ORDER BY step ASC;",
                    (run_id, tenant_id),
                )
            else:
                cur.execute("SELECT * FROM steps WHERE run_id = %s ORDER BY step ASC;", (run_id,))
            rows = cur.fetchall()
            colnames = [desc[0] for desc in cur.description]
            return [dict(zip(colnames, r, strict=False)) for r in rows]

    def save_rule_matches(self, run_id: str, matches: list[Any]) -> int:
        """Persist rule matches for a run."""
        now = datetime.now(UTC).isoformat()
        if self.mock_mode:
            self._mock_store.rule_matches = [
                m for m in self._mock_store.rule_matches if m.get("run_id") != run_id
            ]
            for m in matches:
                v = m if isinstance(m, dict) else vars(m)
                self._mock_store.rule_matches.append(
                    {
                        "run_id": run_id,
                        "rule_id": str(v.get("rule_id", "unknown")),
                        "rule_version": str(v.get("rule_version", "1.0.0")),
                        "category": v.get("category"),
                        "severity": v.get("severity"),
                        "agent": v.get("agent"),
                        "step": v.get("step"),
                        "description": v.get("description"),
                        "matched_at": now,
                    }
                )
            return len(matches)

        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()

        with self._live_conn.cursor() as cur:
            cur.execute("DELETE FROM rule_matches WHERE run_id = %s;", (run_id,))
            insert_sql = """
            INSERT INTO rule_matches (run_id, rule_id, rule_version, category, severity, agent, step, description, matched_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
            """
            for m in matches:
                v = m if isinstance(m, dict) else vars(m)
                cur.execute(
                    insert_sql,
                    (
                        run_id,
                        str(v.get("rule_id", "unknown")),
                        str(v.get("rule_version", "1.0.0")),
                        v.get("category"),
                        v.get("severity"),
                        v.get("agent"),
                        v.get("step"),
                        v.get("description"),
                        now,
                    ),
                )
        self._live_conn.commit()
        return len(matches)

    def get_rule_matches(self, run_id: str) -> list[dict[str, Any]]:
        """Fetch all stored rule matches for a run."""
        if self.mock_mode:
            return [m for m in self._mock_store.rule_matches if m["run_id"] == run_id]

        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()

        with self._live_conn.cursor() as cur:
            cur.execute("SELECT * FROM rule_matches WHERE run_id = %s;", (run_id,))
            rows = cur.fetchall()
            colnames = [desc[0] for desc in cur.description]
            return [dict(zip(colnames, r, strict=False)) for r in rows]

    def delete_runs_older_than(self, cutoff_iso: str, dry_run: bool = False) -> list[str]:
        """Delete runs older than cutoff_iso."""
        if self.mock_mode:
            affected = [
                rid
                for rid, r in self._mock_store.runs.items()
                if r.get("timestamp", "") < cutoff_iso
            ]
            if not dry_run:
                for rid in affected:
                    self._mock_store.runs.pop(rid, None)
                    self._mock_store.steps = [
                        s for s in self._mock_store.steps if s["run_id"] != rid
                    ]
                    self._mock_store.metrics = [
                        m for m in self._mock_store.metrics if m["run_id"] != rid
                    ]
                    self._mock_store.analysis = [
                        a for a in self._mock_store.analysis if a["run_id"] != rid
                    ]
                    self._mock_store.rule_matches = [
                        rm for rm in self._mock_store.rule_matches if rm["run_id"] != rid
                    ]
            return affected

        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()

        with self._live_conn.cursor() as cur:
            cur.execute("SELECT run_id FROM runs WHERE timestamp < %s;", (cutoff_iso,))
            affected = [r[0] for r in cur.fetchall()]
            if not dry_run and affected:
                cur.execute("DELETE FROM runs WHERE timestamp < %s;", (cutoff_iso,))
                self._live_conn.commit()
            return affected

    # ── DatabaseManager Parity Methods (Tier 2) ──────────────────────────────

    def get_steps_for_run(self, run_id: str, tenant_id: str | None = None) -> list[dict[str, Any]]:
        """Alias for get_steps providing DatabaseManager parity."""
        eff_tenant = (
            tenant_id
            if tenant_id is not None
            else (self._mock_store.current_session_tenant if self.mock_mode else None)
        )
        return self.get_steps(run_id, tenant_id=eff_tenant)

    def get_metrics_for_run(
        self, run_id: str, tenant_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Alias for query_metrics providing DatabaseManager parity."""
        eff_tenant = (
            tenant_id
            if tenant_id is not None
            else (self._mock_store.current_session_tenant if self.mock_mode else None)
        )
        return self.query_metrics(run_id, tenant_id=eff_tenant)

    def insert_rule_matches(self, run_id: str, matches: list[Any], conn: Any = None) -> int:
        """Alias for save_rule_matches providing DatabaseManager parity."""
        return self.save_rule_matches(run_id, matches)

    def get_rule_matches_for_run(self, run_id: str) -> list[dict[str, Any]]:
        """Alias for get_rule_matches providing DatabaseManager parity."""
        return self.get_rule_matches(run_id)

    def insert_analysis(
        self,
        run_id: str,
        analyzer: str,
        timestamp: str,
        schema_version: str = SCHEMA_VERSION,
        step: int | None = None,
        category: str | None = None,
        verdict: str | None = None,
        confidence: float = 0.0,
        details: dict[str, Any] | None = None,
        conn: Any = None,
        tenant_id: str = "default",
        org_id: str = "default",
    ) -> None:
        """DatabaseManager-compatible wrapper around save_analysis."""
        self.save_analysis(
            run_id=run_id,
            analyzer=analyzer,
            timestamp=timestamp,
            schema_version=schema_version,
            step=step,
            category=category,
            verdict=verdict,
            confidence=confidence,
            details=details,
            tenant_id=tenant_id,
            org_id=org_id,
        )

    def get_analysis(
        self,
        run_id: str,
        analyzer: str | None = None,
        tenant_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch analysis records for a run, optionally filtered by analyzer and tenant_id."""
        eff_tenant = (
            tenant_id
            if tenant_id is not None
            else (self._mock_store.current_session_tenant if self.mock_mode else None)
        )
        if self.mock_mode:
            rows = [a for a in self._mock_store.analysis if a["run_id"] == run_id]
            if eff_tenant is not None:
                rows = [a for a in rows if a.get("tenant_id", "default") == eff_tenant]
            if analyzer is not None:
                rows = [a for a in rows if a.get("analyzer") == analyzer]
            return [dict(r) for r in rows]

        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()

        query = "SELECT * FROM analysis WHERE run_id = %s"
        params: list[Any] = [run_id]
        if tenant_id is not None:
            query += " AND tenant_id = %s"
            params.append(tenant_id)
        if analyzer is not None:
            query += " AND analyzer = %s"
            params.append(analyzer)
        query += " ORDER BY id ASC;"

        with self._live_conn.cursor() as cur:
            cur.execute(query, tuple(params))
            db_rows = cur.fetchall()
            colnames = [desc[0] for desc in cur.description]
            return [dict(zip(colnames, r, strict=False)) for r in db_rows]

    def insert_metric(
        self,
        run_id: str,
        metric_name: str,
        metric_value: float,
        timestamp: str,
        schema_version: str = SCHEMA_VERSION,
        step: int | None = None,
        agent: str | None = None,
        metric_unit: str = "",
        conn: Any = None,
        tenant_id: str = "default",
        org_id: str = "default",
    ) -> None:
        """Insert a single named metric row."""
        if self.mock_mode:
            self._mock_store.metrics.append(
                {
                    "run_id": run_id,
                    "step": step,
                    "agent": agent,
                    "metric_name": metric_name,
                    "metric_value": metric_value,
                    "metric_unit": metric_unit,
                    "timestamp": timestamp,
                    "schema_version": schema_version,
                    "tenant_id": tenant_id,
                    "org_id": org_id,
                }
            )
            return

        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()

        sql = """
        INSERT INTO metrics (run_id, step, agent, metric_name, metric_value, metric_unit, timestamp, schema_version, tenant_id, org_id)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
        """
        with self._live_conn.cursor() as cur:
            cur.execute(
                sql,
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
        self._live_conn.commit()

    def save_blast_radius(self, report: Any, conn: Any = None) -> None:
        """Persist a BlastRadiusReport into the analysis & metrics tables."""
        report_dict = report.model_dump() if hasattr(report, "model_dump") else dict(report)
        run_id = str(report_dict.get("run_id", ""))
        ts = _iso(report_dict.get("timestamp", datetime.now(UTC).isoformat()))
        schema_ver = str(report_dict.get("schema_version", SCHEMA_VERSION))
        t_id = str(report_dict.get("tenant_id", "default") or "default")
        o_id = str(report_dict.get("org_id", "default") or "default")
        self.save_analysis(
            run_id=run_id,
            analyzer="blast_radius",
            category="causal",
            verdict="calculated",
            confidence=1.0,
            details=report_dict,
            timestamp=ts,
            schema_version=schema_ver,
            tenant_id=t_id,
            org_id=o_id,
        )
        self.insert_metric(
            run_id,
            "wasted_cost_usd",
            float(report_dict.get("wasted_cost_usd", 0.0)),
            ts,
            schema_ver,
            metric_unit="USD",
            tenant_id=t_id,
            org_id=o_id,
        )

    def get_blast_radius(self, run_id: str, tenant_id: str | None = None) -> dict[str, Any] | None:
        """Fetch the latest blast radius analysis payload for a run, optionally tenant-scoped."""
        rows = self.get_analysis(run_id, analyzer="blast_radius", tenant_id=tenant_id)
        if not rows:
            return None
        raw = rows[-1].get("details_json")
        if isinstance(raw, dict):
            return raw
        if not raw:
            return None
        try:
            return json.loads(str(raw))
        except Exception:
            return None

    def save_remediation_patch(self, patch: Any, conn: Any = None) -> None:
        """Persist a RemediationPatch into the analysis table."""
        patch_dict = patch.model_dump() if hasattr(patch, "model_dump") else dict(patch)
        run_id = str(patch_dict.get("run_id", ""))
        ts = _iso(patch_dict.get("timestamp", datetime.now(UTC).isoformat()))
        schema_ver = str(patch_dict.get("schema_version", SCHEMA_VERSION))
        conf = float(patch_dict.get("confidence", 0.9))
        t_id = str(patch_dict.get("tenant_id", "default") or "default")
        o_id = str(patch_dict.get("org_id", "default") or "default")
        self.save_analysis(
            run_id=run_id,
            analyzer="prompt_fixer",
            category="remediation",
            verdict="patch_generated",
            confidence=conf,
            details=patch_dict,
            timestamp=ts,
            schema_version=schema_ver,
            tenant_id=t_id,
            org_id=o_id,
        )

    def get_remediation_patch(
        self,
        run_id: str,
        tenant_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Fetch the latest prompt remediation patch for a run, optionally tenant-scoped."""
        rows = self.get_analysis(run_id, analyzer="prompt_fixer", tenant_id=tenant_id)
        if not rows:
            return None
        raw = rows[-1].get("details_json")
        if isinstance(raw, dict):
            return raw
        if not raw:
            return None
        try:
            return json.loads(str(raw))
        except Exception:
            return None

    # ── Persistent API Keys (Tier 2) ─────────────────────────────────────────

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
        """Persist a hashed API key record."""
        now_iso = created_at or datetime.now(UTC).isoformat()
        scopes_list = [str(s) for s in (scopes or ["runs:read"])]
        record = {
            "key_id": key_id,
            "key_prefix": key_prefix,
            "key_hash": key_hash,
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
        if self.mock_mode:
            self._mock_store.api_keys[key_id] = dict(record)
        else:
            if self._live_conn is None:
                self._live_conn = self._connect_with_retry()
            with self._live_conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO api_keys (
                        key_id, key_prefix, key_hash, name, user_id,
                        tenant_id, org_id, scopes_json, created_at, expires_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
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
            self._live_conn.commit()
        public_record = dict(record)
        public_record.pop("key_hash", None)
        return public_record

    @staticmethod
    def _normalize_pg_api_key(row: dict[str, Any], *, include_hash: bool = False) -> dict[str, Any]:
        d = dict(row)
        if "scopes_json" in d:
            raw_scopes = d.pop("scopes_json")
            d["scopes"] = (
                raw_scopes if isinstance(raw_scopes, list) else json.loads(raw_scopes or "[]")
            )
        for ts_field in ("created_at", "expires_at", "revoked_at", "last_used_at"):
            if d.get(ts_field) is not None and not isinstance(d[ts_field], str):
                d[ts_field] = _iso(d[ts_field])
        if not include_hash:
            d.pop("key_hash", None)
        return d

    def get_api_key_by_hash(self, key_hash: str) -> dict[str, Any] | None:
        """Lookup a persisted API key by its SHA-256 hex digest."""
        if self.mock_mode:
            for rec in self._mock_store.api_keys.values():
                if rec.get("key_hash") == key_hash:
                    return dict(rec)
            return None
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            cur.execute("SELECT * FROM api_keys WHERE key_hash = %s;", (key_hash,))
            row = cur.fetchone()
            if not row:
                return None
            colnames = [desc[0] for desc in cur.description]
            return self._normalize_pg_api_key(
                dict(zip(colnames, row, strict=False)), include_hash=True
            )

    def get_api_key(
        self,
        key_id: str,
        tenant_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Fetch API key metadata (without hash) by key_id, optionally tenant-scoped."""
        eff_tenant = (
            tenant_id
            if tenant_id is not None
            else (self._mock_store.current_session_tenant if self.mock_mode else None)
        )
        if self.mock_mode:
            rec = self._mock_store.api_keys.get(key_id)
            if not rec:
                return None
            if eff_tenant is not None and rec.get("tenant_id", "default") != eff_tenant:
                return None
            return self._normalize_pg_api_key(rec, include_hash=False)
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            if tenant_id is not None:
                cur.execute(
                    "SELECT * FROM api_keys WHERE key_id = %s AND tenant_id = %s;",
                    (key_id, tenant_id),
                )
            else:
                cur.execute("SELECT * FROM api_keys WHERE key_id = %s;", (key_id,))
            row = cur.fetchone()
            if not row:
                return None
            colnames = [desc[0] for desc in cur.description]
            return self._normalize_pg_api_key(
                dict(zip(colnames, row, strict=False)), include_hash=False
            )

    def list_api_keys(
        self,
        tenant_id: str | None = None,
        include_revoked: bool = False,
    ) -> list[dict[str, Any]]:
        """List API key metadata rows, newest first, optionally scoped by tenant_id."""
        eff_tenant = (
            tenant_id
            if tenant_id is not None
            else (self._mock_store.current_session_tenant if self.mock_mode else None)
        )
        if self.mock_mode:
            rows = list(self._mock_store.api_keys.values())
            if eff_tenant is not None:
                rows = [r for r in rows if r.get("tenant_id", "default") == eff_tenant]
            if not include_revoked:
                rows = [r for r in rows if r.get("revoked_at") is None]
            rows.sort(key=lambda r: str(r.get("created_at", "")), reverse=True)
            return [self._normalize_pg_api_key(r, include_hash=False) for r in rows]
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        query = "SELECT * FROM api_keys"
        filters: list[str] = []
        params: list[Any] = []
        if tenant_id is not None:
            filters.append("tenant_id = %s")
            params.append(tenant_id)
        if not include_revoked:
            filters.append("revoked_at IS NULL")
        if filters:
            query += " WHERE " + " AND ".join(filters)
        query += " ORDER BY created_at DESC;"
        with self._live_conn.cursor() as cur:
            cur.execute(query, tuple(params))
            db_rows = cur.fetchall()
            colnames = [desc[0] for desc in cur.description]
            return [
                self._normalize_pg_api_key(dict(zip(colnames, r, strict=False)), include_hash=False)
                for r in db_rows
            ]

    def revoke_api_key(self, key_id: str, tenant_id: str | None = None) -> bool:
        """Revoke an API key immediately."""
        now_iso = datetime.now(UTC).isoformat()
        eff_tenant = (
            tenant_id
            if tenant_id is not None
            else (self._mock_store.current_session_tenant if self.mock_mode else None)
        )
        if self.mock_mode:
            rec = self._mock_store.api_keys.get(key_id)
            if not rec or rec.get("revoked_at") is not None:
                return False
            if eff_tenant is not None and rec.get("tenant_id", "default") != eff_tenant:
                return False
            rec["revoked_at"] = now_iso
            return True
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            if tenant_id is not None:
                cur.execute(
                    "UPDATE api_keys SET revoked_at = %s WHERE key_id = %s AND tenant_id = %s AND revoked_at IS NULL;",
                    (now_iso, key_id, tenant_id),
                )
            else:
                cur.execute(
                    "UPDATE api_keys SET revoked_at = %s WHERE key_id = %s AND revoked_at IS NULL;",
                    (now_iso, key_id),
                )
            revoked = cur.rowcount > 0
        self._live_conn.commit()
        return revoked

    def touch_api_key_usage(self, key_id: str) -> None:
        """Record last_used_at timestamp for an API key."""
        now_iso = datetime.now(UTC).isoformat()
        if self.mock_mode:
            rec = self._mock_store.api_keys.get(key_id)
            if rec:
                rec["last_used_at"] = now_iso
            return
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            cur.execute(
                "UPDATE api_keys SET last_used_at = %s WHERE key_id = %s;", (now_iso, key_id)
            )
        self._live_conn.commit()

    # ── Persistent Analysis Jobs (Tier 2) ────────────────────────────────────

    def save_analysis_job(self, job_dict: dict[str, Any]) -> None:
        """Upsert an AnalysisJob payload into PostgreSQL."""
        now_iso = datetime.now(UTC).isoformat()
        job_id = str(job_dict["job_id"])
        run_id = str(job_dict["run_id"])
        tenant_id = str(job_dict.get("tenant_id") or "default")
        status_val = job_dict.get("status", "queued")
        status_str = status_val.value if hasattr(status_val, "value") else str(status_val)
        created_at = str(job_dict.get("created_at") or now_iso)
        if self.mock_mode:
            self._mock_store.analysis_jobs[job_id] = {
                "job_id": job_id,
                "run_id": run_id,
                "tenant_id": tenant_id,
                "status": status_str,
                "payload_json": dict(job_dict),
                "created_at": created_at,
                "updated_at": now_iso,
            }
            return
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO analysis_jobs (job_id, run_id, tenant_id, status, payload_json, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (job_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    payload_json = EXCLUDED.payload_json,
                    updated_at = EXCLUDED.updated_at;
                """,
                (job_id, run_id, tenant_id, status_str, json.dumps(job_dict), created_at, now_iso),
            )
        self._live_conn.commit()

    def get_analysis_job(
        self,
        job_id: str,
        tenant_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Fetch a persisted AnalysisJob dict by job_id, optionally tenant-scoped."""
        eff_tenant = (
            tenant_id
            if tenant_id is not None
            else (self._mock_store.current_session_tenant if self.mock_mode else None)
        )
        if self.mock_mode:
            rec = self._mock_store.analysis_jobs.get(job_id)
            if not rec:
                return None
            if eff_tenant is not None and rec.get("tenant_id", "default") != eff_tenant:
                return None
            return dict(rec["payload_json"])
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            if tenant_id is not None:
                cur.execute(
                    "SELECT payload_json FROM analysis_jobs WHERE job_id = %s AND tenant_id = %s;",
                    (job_id, tenant_id),
                )
            else:
                cur.execute("SELECT payload_json FROM analysis_jobs WHERE job_id = %s;", (job_id,))
            row = cur.fetchone()
            if not row or not row[0]:
                return None
            return row[0] if isinstance(row[0], dict) else json.loads(str(row[0]))

    def list_analysis_jobs(
        self,
        run_id: str | None = None,
        tenant_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """List persisted AnalysisJob dicts, newest first."""
        eff_tenant = (
            tenant_id
            if tenant_id is not None
            else (self._mock_store.current_session_tenant if self.mock_mode else None)
        )
        if self.mock_mode:
            recs = list(self._mock_store.analysis_jobs.values())
            if run_id is not None:
                recs = [r for r in recs if r["run_id"] == run_id]
            if eff_tenant is not None:
                recs = [r for r in recs if r.get("tenant_id", "default") == eff_tenant]
            recs.sort(key=lambda r: str(r.get("created_at", "")), reverse=True)
            return [dict(r["payload_json"]) for r in recs[:limit]]
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        query = "SELECT payload_json FROM analysis_jobs"
        filters: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            filters.append("run_id = %s")
            params.append(run_id)
        if tenant_id is not None:
            filters.append("tenant_id = %s")
            params.append(tenant_id)
        if filters:
            query += " WHERE " + " AND ".join(filters)
        query += " ORDER BY created_at DESC LIMIT %s;"
        params.append(limit)
        with self._live_conn.cursor() as cur:
            cur.execute(query, tuple(params))
            rows = cur.fetchall()
            return [r[0] if isinstance(r[0], dict) else json.loads(str(r[0])) for r in rows]

    def delete_expired_analysis_jobs(self, cutoff_iso: str) -> int:
        """Delete completed/failed analysis jobs older than cutoff_iso."""
        if self.mock_mode:
            to_del = [
                jid
                for jid, r in self._mock_store.analysis_jobs.items()
                if r.get("status") in ("completed", "failed")
                and r.get("updated_at", "") < cutoff_iso
            ]
            for jid in to_del:
                self._mock_store.analysis_jobs.pop(jid, None)
            return len(to_del)
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            cur.execute(
                "DELETE FROM analysis_jobs WHERE status IN ('completed', 'failed') AND updated_at < %s;",
                (cutoff_iso,),
            )
            deleted = cur.rowcount
        self._live_conn.commit()
        return deleted

    def clear_analysis_jobs(self) -> None:
        """Clear persisted analysis jobs."""
        if self.mock_mode:
            self._mock_store.analysis_jobs.clear()
            return
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            cur.execute("DELETE FROM analysis_jobs;")
        self._live_conn.commit()

    # ── Shared SQL Rate Limit Buckets (Tier 2) ───────────────────────────────

    def increment_rate_limit_bucket(
        self,
        bucket_key: str,
        window_seconds: int,
        now_ts: float | None = None,
    ) -> tuple[int, float]:
        """Atomically increment a fixed-window rate limit counter."""
        now = time.time() if now_ts is None else now_ts
        new_reset = now + float(window_seconds)
        if self.mock_mode:
            existing = self._mock_store.rate_limit_buckets.get(bucket_key)
            if existing is None or existing[1] <= now:
                self._mock_store.rate_limit_buckets[bucket_key] = (1, new_reset)
                return 1, new_reset
            new_count = existing[0] + 1
            self._mock_store.rate_limit_buckets[bucket_key] = (new_count, existing[1])
            return new_count, existing[1]
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO rate_limit_buckets (bucket_key, count, reset_at)
                VALUES (%s, 1, %s)
                ON CONFLICT (bucket_key) DO UPDATE SET
                    count = CASE
                        WHEN rate_limit_buckets.reset_at <= %s THEN 1
                        ELSE rate_limit_buckets.count + 1
                    END,
                    reset_at = CASE
                        WHEN rate_limit_buckets.reset_at <= %s THEN %s
                        ELSE rate_limit_buckets.reset_at
                    END
                RETURNING count, reset_at;
                """,
                (bucket_key, new_reset, now, now, new_reset),
            )
            row = cur.fetchone()
        self._live_conn.commit()
        return (int(row[0]), float(row[1])) if row else (1, new_reset)

    def purge_expired_rate_limit_buckets(self, now_ts: float | None = None) -> int:
        """Remove expired rate limit buckets."""
        now = time.time() if now_ts is None else now_ts
        if self.mock_mode:
            expired = [k for k, (_, r) in self._mock_store.rate_limit_buckets.items() if r <= now]
            for k in expired:
                self._mock_store.rate_limit_buckets.pop(k, None)
            return len(expired)
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            cur.execute("DELETE FROM rate_limit_buckets WHERE reset_at <= %s;", (now,))
            deleted = cur.rowcount
        self._live_conn.commit()
        return deleted

    def clear_rate_limit_buckets(self) -> None:
        """Clear all rate limit buckets."""
        if self.mock_mode:
            self._mock_store.rate_limit_buckets.clear()
            return
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            cur.execute("DELETE FROM rate_limit_buckets;")
        self._live_conn.commit()

    # ── Distributed OTLP Span Buffer (Tier 3) ────────────────────────────────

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
        """Append incoming OTLP spans into a shared PostgreSQL buffer row."""
        bkey = f"{tenant_id}::{trace_id}"
        if self.mock_mode:
            existing = self._mock_store.otlp_span_buffer.get(bkey)
            if existing is None:
                self._mock_store.otlp_span_buffer[bkey] = {
                    "trace_id": trace_id,
                    "tenant_id": tenant_id,
                    "org_id": org_id,
                    "raw_spans": list(spans),
                    "resource_attrs": dict(resource_attrs),
                    "first_seen_ts": now_ts,
                    "last_updated_ts": now_ts,
                    "batch_count": 1,
                }
            else:
                existing["raw_spans"].extend(spans)
                for k, v in resource_attrs.items():
                    if k not in existing["resource_attrs"] or not existing["resource_attrs"][k]:
                        existing["resource_attrs"][k] = v
                existing["last_updated_ts"] = now_ts
                existing["batch_count"] = int(existing["batch_count"]) + 1
            return

        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            cur.execute(
                "SELECT raw_spans_json, resource_attrs_json, batch_count FROM otlp_span_buffer WHERE buffer_key = %s FOR UPDATE;",
                (bkey,),
            )
            row = cur.fetchone()
            if row is None:
                cur.execute(
                    """
                    INSERT INTO otlp_span_buffer
                        (buffer_key, tenant_id, org_id, trace_id, raw_spans_json,
                         resource_attrs_json, first_seen_ts, last_updated_ts, batch_count)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 1);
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
                merged_spans = row[0] if isinstance(row[0], list) else json.loads(str(row[0]))
                merged_spans.extend(spans)
                merged_attrs = row[1] if isinstance(row[1], dict) else json.loads(str(row[1]))
                for k, v in resource_attrs.items():
                    if k not in merged_attrs or not merged_attrs[k]:
                        merged_attrs[k] = v
                cur.execute(
                    """
                    UPDATE otlp_span_buffer
                    SET raw_spans_json = %s, resource_attrs_json = %s,
                        last_updated_ts = %s, batch_count = %s
                    WHERE buffer_key = %s;
                    """,
                    (
                        json.dumps(merged_spans),
                        json.dumps(merged_attrs),
                        now_ts,
                        int(row[2]) + 1,
                        bkey,
                    ),
                )
        self._live_conn.commit()

    def has_otlp_buffer(self, tenant_id: str, trace_id: str) -> bool:
        """Return True if a buffered OTLP trace exists."""
        bkey = f"{tenant_id}::{trace_id}"
        if self.mock_mode:
            return bkey in self._mock_store.otlp_span_buffer
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            cur.execute("SELECT 1 FROM otlp_span_buffer WHERE buffer_key = %s;", (bkey,))
            return cur.fetchone() is not None

    @staticmethod
    def _decode_pg_otlp_row(row: dict[str, Any]) -> dict[str, Any]:
        spans = row["raw_spans_json"]
        attrs = row["resource_attrs_json"]
        return {
            "trace_id": str(row["trace_id"]),
            "tenant_id": str(row["tenant_id"]),
            "org_id": str(row["org_id"]),
            "raw_spans": spans if isinstance(spans, list) else json.loads(str(spans)),
            "resource_attrs": attrs if isinstance(attrs, dict) else json.loads(str(attrs)),
            "first_seen_ts": float(row["first_seen_ts"]),
            "last_updated_ts": float(row["last_updated_ts"]),
            "batch_count": int(row["batch_count"]),
        }

    def pop_otlp_buffer(self, tenant_id: str, trace_id: str) -> dict[str, Any] | None:
        """Atomically fetch and remove a buffered OTLP trace."""
        bkey = f"{tenant_id}::{trace_id}"
        if self.mock_mode:
            rec = self._mock_store.otlp_span_buffer.pop(bkey, None)
            return dict(rec) if rec else None
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            cur.execute("DELETE FROM otlp_span_buffer WHERE buffer_key = %s RETURNING *;", (bkey,))
            row = cur.fetchone()
            if not row:
                self._live_conn.commit()
                return None
            colnames = [desc[0] for desc in cur.description]
        self._live_conn.commit()
        return self._decode_pg_otlp_row(dict(zip(colnames, row, strict=False)))

    def pop_expired_otlp_buffers(self, cutoff_ts: float) -> list[dict[str, Any]]:
        """Atomically pop all buffered OTLP traces whose last_updated_ts <= cutoff_ts."""
        if self.mock_mode:
            keys = [
                k
                for k, v in self._mock_store.otlp_span_buffer.items()
                if float(v["last_updated_ts"]) <= cutoff_ts
            ]
            return [dict(self._mock_store.otlp_span_buffer.pop(k)) for k in keys]
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            cur.execute(
                "DELETE FROM otlp_span_buffer WHERE last_updated_ts <= %s RETURNING *;",
                (cutoff_ts,),
            )
            rows = cur.fetchall()
            colnames = [desc[0] for desc in cur.description] if rows else []
        self._live_conn.commit()
        return [self._decode_pg_otlp_row(dict(zip(colnames, r, strict=False))) for r in rows]

    def pop_all_otlp_buffers(self, tenant_id: str | None = None) -> list[dict[str, Any]]:
        """Pop all buffered OTLP traces, optionally filtered by tenant_id."""
        if self.mock_mode:
            keys = [
                k
                for k, v in self._mock_store.otlp_span_buffer.items()
                if tenant_id is None or v.get("tenant_id") == tenant_id
            ]
            return [dict(self._mock_store.otlp_span_buffer.pop(k)) for k in keys]
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            if tenant_id is not None:
                cur.execute(
                    "DELETE FROM otlp_span_buffer WHERE tenant_id = %s RETURNING *;",
                    (tenant_id,),
                )
            else:
                cur.execute("DELETE FROM otlp_span_buffer RETURNING *;")
            rows = cur.fetchall()
            colnames = [desc[0] for desc in cur.description] if rows else []
        self._live_conn.commit()
        return [self._decode_pg_otlp_row(dict(zip(colnames, r, strict=False))) for r in rows]

    def count_otlp_buffers(
        self,
        tenant_id: str | None = None,
        trace_id: str | None = None,
    ) -> tuple[int, int]:
        """Return (pending_trace_count, pending_span_count)."""
        if self.mock_mode:
            if trace_id is not None:
                rec = self._mock_store.otlp_span_buffer.get(f"{tenant_id or 'default'}::{trace_id}")
                return (1, len(rec["raw_spans"])) if rec else (0, 0)
            recs = [
                v
                for v in self._mock_store.otlp_span_buffer.values()
                if tenant_id is None or v.get("tenant_id") == tenant_id
            ]
            return len(recs), sum(len(r["raw_spans"]) for r in recs)
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            if trace_id is not None:
                bkey = f"{tenant_id or 'default'}::{trace_id}"
                cur.execute(
                    "SELECT raw_spans_json FROM otlp_span_buffer WHERE buffer_key = %s;", (bkey,)
                )
            elif tenant_id is not None:
                cur.execute(
                    "SELECT raw_spans_json FROM otlp_span_buffer WHERE tenant_id = %s;",
                    (tenant_id,),
                )
            else:
                cur.execute("SELECT raw_spans_json FROM otlp_span_buffer;")
            rows = cur.fetchall()
        total_spans = sum(
            len(r[0] if isinstance(r[0], list) else json.loads(str(r[0]))) for r in rows
        )
        return len(rows), total_spans

    def clear_otlp_buffers(self) -> None:
        """Clear all buffered OTLP traces."""
        if self.mock_mode:
            self._mock_store.otlp_span_buffer.clear()
            return
        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()
        with self._live_conn.cursor() as cur:
            cur.execute("DELETE FROM otlp_span_buffer;")
        self._live_conn.commit()

    def table_counts(self) -> dict[str, int]:
        """Return row counts for all tables."""
        if self.mock_mode:
            return {
                "runs": len(self._mock_store.runs),
                "steps": len(self._mock_store.steps),
                "analysis": len(self._mock_store.analysis),
                "metrics": len(self._mock_store.metrics),
                "rule_matches": len(self._mock_store.rule_matches),
            }

        if self._live_conn is None:
            self._live_conn = self._connect_with_retry()

        counts = {}
        with self._live_conn.cursor() as cur:
            for tbl in ("runs", "steps", "analysis", "metrics", "rule_matches"):
                cur.execute(f"SELECT COUNT(*) FROM {tbl};")  # noqa: S608
                row = cur.fetchone()
                counts[tbl] = row[0] if row else 0
        return counts


def _iso(value: Any) -> str:
    """Convert any timestamp to ISO string, ensuring UTC-aware."""
    if hasattr(value, "isoformat"):
        if hasattr(value, "tzinfo") and value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value.isoformat()
    return str(value)
